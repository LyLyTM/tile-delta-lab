"""Null-expert adaptive-compute MoE simulation (NuXS-style).

NuXS (arXiv:2612.27681) adds one zero-output "null" router row per layer
(null-cycling), then makes kernels and expert parallelism null-aware:
only real routes are processed / balanced / communicated, while static
shapes are preserved for CUDA Graph replay.  Reported: 50% null
assignments cut MoE layer latency 35.2% in training at 32K tokens and
34.1-43.6% in serving, against a FLOP ideal of 43.6%; at a 75% null
target a calibrated null row reaches NTP loss 0.49 vs 0.90 for a
zero-initialized row.

This module isolates the mechanism on synthetic tokens.  Each token has
a latent need; each of its K routing slots has a true marginal value
(need x slot decay x lognormal noise).  A slot goes null when its
*predicted* value falls below a threshold -- the null-row bias.  The
questions measured:

* calibration: bisection on the bias hits a target null fraction
  exactly, and what a zero-initialized bias does instead;
* quality proxy: true value dropped by calibrated routing vs oracle
  (drop the truly least valuable slots), random dropping, and a
  per-token cap, at the same null fraction;
* where nulls land: easy vs hard tokens, early vs late slots, tokens
  losing every slot;
* drift: a bias calibrated on one need distribution applied to a
  shifted one, and an integral controller that re-calibrates online;
* scheduling: padded static capacity vs null-aware processing with
  CUDA-Graph-style shape buckets, expert-to-device balance (static
  partition vs greedy LPT on real routes), communication volume;
* inversion of the published latency numbers into implied fixed
  fractions and realized share of the FLOP ideal.

Pure Python, no dependencies.  The dropped-value proxy is not NTP loss;
it measures how much of the routing decision is signal vs noise.
"""

from __future__ import annotations

import bisect
import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Slot:
    token: int
    index: int          # 0..K-1, earlier = router's preferred slot
    expert: int
    value: float        # true marginal value of this route
    predicted: float    # router's estimate (value + estimation noise)
    hard: bool          # token drawn from the hard component


def make_slots(
    n_tokens: int = 4000,
    k: int = 8,
    n_experts: int = 64,
    hard_frac: float = 0.35,
    need_easy: float = 0.25,
    need_hard: float = 1.6,
    need_spread: float = 0.55,
    slot_decay: float = 0.82,
    value_noise: float = 0.35,
    pred_noise: float = 0.45,
    expert_skew: float = 0.0,
    seed: int = 7,
) -> list[Slot]:
    """Synthetic routing slots with known true marginal values.

    Token need is a two-component lognormal mixture (easy/hard).
    Slot j's value decays geometrically -- later slots matter less.
    The router sees value perturbed by multiplicative noise; pred_noise
    is the knob for how well the null row can tell valuable routes
    from worthless ones.  expert_skew > 0 concentrates routes on a
    few popular experts (Zipf-ish popularity weights).
    """
    rng = random.Random(seed)
    weights = [(i + 1) ** (-expert_skew) for i in range(n_experts)]
    total = sum(weights)
    cumulative, acc = [], 0.0
    for w in weights:
        acc += w / total
        cumulative.append(acc)
    slots: list[Slot] = []
    for t in range(n_tokens):
        hard = rng.random() < hard_frac
        mu = math.log(need_hard if hard else need_easy)
        need = math.exp(rng.gauss(mu, need_spread))
        chosen: set[int] = set()
        for j in range(k):
            # sample expert without replacement, popularity-weighted
            for _ in range(50):
                e = min(n_experts - 1, bisect.bisect_left(cumulative, rng.random()))
                if e not in chosen:
                    break
            chosen.add(e)
            value = (
                need
                * (slot_decay ** j)
                * math.exp(rng.gauss(0.0, value_noise))
            )
            predicted = value * math.exp(rng.gauss(0.0, pred_noise))
            slots.append(Slot(t, j, e, value, predicted, hard))
    return slots


def null_fraction(slots: list[Slot], bias: float) -> float:
    """Fraction of slots routed null at this null-row bias (threshold)."""
    if not slots:
        return 0.0
    return sum(1 for s in slots if s.predicted < bias) / len(slots)


def calibrate_bias(slots: list[Slot], target: float, tol: float = 1e-9) -> float:
    """Bisection: the bias whose null fraction equals the target.

    Null fraction is a monotone step function of the bias, so the
    calibrated bias is (essentially) the target quantile of predicted
    values.  Bisection is what an online calibrator can actually run
    without sorting; the quantile is the closed form it converges to.
    """
    if not 0.0 < target < 1.0:
        raise ValueError("target must be in (0, 1)")
    lo, hi = 0.0, max(s.predicted for s in slots) * 2.0 + 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if null_fraction(slots, mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def dropped_value_fraction(slots: list[Slot], null_mask: list[bool]) -> float:
    """Share of total true route value discarded by the null mask."""
    total = sum(s.value for s in slots)
    if total == 0:
        return 0.0
    return sum(s.value for s, m in zip(slots, null_mask) if m) / total


def mask_at_bias(slots: list[Slot], bias: float) -> list[bool]:
    return [s.predicted < bias for s in slots]


def mask_oracle(slots: list[Slot], target: float) -> list[bool]:
    """Drop the truly least valuable `target` fraction of slots."""
    n_drop = round(target * len(slots))
    order = sorted(range(len(slots)), key=lambda i: slots[i].value)
    mask = [False] * len(slots)
    for i in order[:n_drop]:
        mask[i] = True
    return mask


def mask_random(slots: list[Slot], target: float, seed: int = 3) -> list[bool]:
    rng = random.Random(seed)
    n_drop = round(target * len(slots))
    idx = list(range(len(slots)))
    rng.shuffle(idx)
    mask = [False] * len(slots)
    for i in idx[:n_drop]:
        mask[i] = True
    return mask


def mask_per_token_cap(slots: list[Slot], target: float, k: int) -> list[bool]:
    """Every token keeps the same number of real slots (difficulty-blind).

    Keeps round((1-target)*K) best-predicted slots per token.  This is
    what a static top-m router does; adaptive routing should beat it
    by spending slots where need is high.
    """
    keep = max(0, min(k, round((1.0 - target) * k)))
    by_token: dict[int, list[int]] = {}
    for i, s in enumerate(slots):
        by_token.setdefault(s.token, []).append(i)
    mask = [True] * len(slots)
    for idxs in by_token.values():
        ranked = sorted(idxs, key=lambda i: -slots[i].predicted)
        for i in ranked[:keep]:
            mask[i] = False
    return mask


@dataclass(frozen=True)
class NullProfile:
    null_frac: float
    null_frac_easy: float
    null_frac_hard: float
    null_frac_first_slot: float
    null_frac_last_slot: float
    tokens_all_null: float      # fraction of tokens losing every slot
    tokens_all_real: float
    mean_real_per_token: float


def null_profile(slots: list[Slot], mask: list[bool], k: int) -> NullProfile:
    easy = [m for s, m in zip(slots, mask) if not s.hard]
    hard = [m for s, m in zip(slots, mask) if s.hard]
    first = [m for s, m in zip(slots, mask) if s.index == 0]
    last = [m for s, m in zip(slots, mask) if s.index == k - 1]
    per_token: dict[int, int] = {}
    for s, m in zip(slots, mask):
        per_token[s.token] = per_token.get(s.token, 0) + (0 if m else 1)
    counts = list(per_token.values())
    frac = lambda xs: sum(xs) / len(xs) if xs else 0.0
    return NullProfile(
        null_frac=frac(mask),
        null_frac_easy=frac(easy),
        null_frac_hard=frac(hard),
        null_frac_first_slot=frac(first),
        null_frac_last_slot=frac(last),
        tokens_all_null=frac([c == 0 for c in counts]),
        tokens_all_real=frac([c == k for c in counts]),
        mean_real_per_token=sum(counts) / len(counts) if counts else 0.0,
    )


def controller_trace(
    batches: list[list[Slot]],
    target: float,
    bias0: float,
    gain: float = 0.6,
) -> list[tuple[float, float]]:
    """Integral controller on log-bias: (bias, realized null frac) per batch.

    log bias += gain * (target - realized) is the natural update
    because null fraction responds to the bias multiplicatively
    (predicted values are lognormal-ish).  Returns the trace so
    convergence / oscillation under distribution shift is visible.
    """
    bias = bias0
    trace = []
    for batch in batches:
        realized = null_fraction(batch, bias)
        trace.append((bias, realized))
        bias *= math.exp(gain * (target - realized))
    return trace


# ---------------------------------------------------------------- scheduling

def expert_route_counts(slots: list[Slot], mask: list[bool],
                        n_experts: int) -> list[int]:
    counts = [0] * n_experts
    for s, m in zip(slots, mask):
        if not m:
            counts[s.expert] += 1
    return counts


def padded_capacity(n_tokens: int, k: int, n_experts: int,
                    capacity_factor: float = 1.25) -> int:
    """Static per-expert capacity a padded schedule reserves."""
    return math.ceil(capacity_factor * n_tokens * k / n_experts)


def bucket_round(n: int, bucket: int) -> int:
    """Round up to a static-shape bucket (CUDA Graph replay shapes)."""
    if bucket <= 1:
        return n
    return math.ceil(n / bucket) * bucket


@dataclass(frozen=True)
class Schedule:
    processed: int        # route slots actually computed (incl. padding)
    dropped_overflow: int # real routes dropped for exceeding capacity
    max_device_load: int
    mean_device_load: float
    messages: int         # route payloads communicated


def schedule_padded(slots: list[Slot], n_experts: int, n_devices: int,
                    capacity_factor: float = 1.25) -> Schedule:
    """Pre-NuXS schedule: every slot scheduled, static capacity per expert.

    Experts are statically partitioned across devices.  Compute is
    E * capacity regardless of nulls; routes beyond capacity drop.
    Communication ships every slot (nulls included).
    """
    n_tokens = len({s.token for s in slots})
    k = len(slots) // max(1, n_tokens)
    cap = padded_capacity(n_tokens, k, n_experts, capacity_factor)
    per_device = [0] * n_devices
    experts_per_device = math.ceil(n_experts / n_devices)
    for e in range(n_experts):
        per_device[min(n_devices - 1, e // experts_per_device)] += cap
    counts = expert_route_counts(slots, [False] * len(slots), n_experts)
    dropped = sum(max(0, c - cap) for c in counts)
    return Schedule(
        processed=n_experts * cap,
        dropped_overflow=dropped,
        max_device_load=max(per_device),
        mean_device_load=sum(per_device) / n_devices,
        messages=len(slots),
    )


def schedule_null_aware(slots: list[Slot], mask: list[bool], n_experts: int,
                        n_devices: int, bucket: int = 256,
                        balance: bool = True) -> Schedule:
    """Null-aware schedule: only real routes processed/communicated.

    Static shape is kept by rounding the real-route count up to a
    bucket.  With balance=True experts are assigned to devices by
    greedy LPT on real route counts; otherwise static partition.
    """
    counts = expert_route_counts(slots, mask, n_experts)
    real = sum(counts)
    processed = bucket_round(real, bucket)
    per_device = [0] * n_devices
    if balance:
        for c in sorted(counts, reverse=True):
            d = min(range(n_devices), key=lambda i: per_device[i])
            per_device[d] += c
    else:
        experts_per_device = math.ceil(n_experts / n_devices)
        for e, c in enumerate(counts):
            per_device[min(n_devices - 1, e // experts_per_device)] += c
    return Schedule(
        processed=processed,
        dropped_overflow=0,
        max_device_load=max(per_device) if per_device else 0,
        mean_device_load=(sum(per_device) / n_devices) if n_devices else 0.0,
        messages=real,
    )


def latency_proxy(max_device_ratio: float, message_ratio: float,
                  fixed: float = 0.128, comm_weight: float = 0.15) -> float:
    """Layer latency relative to all-real padded (= 1.0).

    fixed: non-expert share of the layer (attention, norms, router)
    that nulls cannot shrink -- 0.128 is the value implied by NuXS's
    own FLOP ideal (see implied_fixed_fraction).  The compute term
    tracks the slowest device relative to the padded schedule's
    per-device load (straggler), communication the shipped payloads
    relative to shipping every slot.
    """
    return (fixed
            + (1.0 - fixed - comm_weight) * max_device_ratio
            + comm_weight * message_ratio)


# ------------------------------------------------------------------ inversion

def implied_fixed_fraction(null_frac: float, ideal_saving: float) -> float:
    """Fixed (non-shrinkable) layer share implied by a FLOP-ideal saving.

    ideal_saving = null_frac * (1 - fixed).  NuXS: 50% null, ideal
    43.6% -> fixed = 12.8% of the MoE layer does not shrink.
    """
    if null_frac <= 0:
        raise ValueError("null_frac must be positive")
    return 1.0 - ideal_saving / null_frac


def realized_share(observed_saving: float, ideal_saving: float) -> float:
    """What fraction of the FLOP-ideal saving actually showed up."""
    return observed_saving / ideal_saving


def saving_at_null(null_frac: float, fixed: float, efficiency: float) -> float:
    """Latency saving if `efficiency` of the ideal is realized."""
    return efficiency * null_frac * (1.0 - fixed)
