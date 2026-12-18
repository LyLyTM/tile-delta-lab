"""Append-observational distortion (AOD) for KV-cache compression
(arXiv:2612.27765).

AOD's claim: a compressed history can reproduce the *current* attention
output while carrying the wrong historical partition mass (the softmax
denominator).  The error is invisible until new tokens are appended, whose
exact mass is then mixed against a mis-scaled history.  Allocating mixed
precision by future-observable distortion instead of current-output error
reportedly cuts held-out next-token KL by ~10-12% at the same storage cap,
with history blocks compressed independently so errors do not accumulate
across blocks.

This module isolates the mechanism on synthetic history blocks:

* each block i has partition mass m_i and value centroid v_i; compressing it
  with b_i bits perturbs its mass multiplicatively, m_i -> m_i exp(delta_i)
  with sd(delta_i) = s_i 2^(-b_i/2), and adds value noise of the same order;
* a block whose centroid sits near the current output mean is almost
  invisible to current-output error -- reweighting it barely moves the
  output -- yet its mass error is fully exposed once appended tokens with a
  different value mix against the mis-scaled denominator;
* allocation strategies under a total bit budget: uniform, current-output
  greedy, AOD (current + lambda * partition-mass distortion), partition-only
  and an oracle that knows the future append share;
* exact common-scale invariance now vs after append, Monte-Carlo current /
  post-append output error, block-error independence vs shared-codebook
  correlation, calibration shift of the append distribution, and an
  inversion of the reported KL reduction into the implied partition share
  of total distortion.

Pure Python, seeded, no dependencies.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

# Value-centroid noise relative to log-mass sensitivity: values are
# compressed on a separate path, so this module keeps their noise small
# and isolates the key/partition-mass mechanism AOD is about.
VALUE_NOISE = 0.25


@dataclass(frozen=True)
class Block:
    """One independently compressed history block."""

    mass: float  # share of historical partition mass (sums to 1)
    value: tuple[float, ...]  # value centroid
    sensitivity: float  # s_i: log-mass error sd at 0 bits


def make_blocks(
    n_blocks: int = 32,
    dim: int = 8,
    seed: int = 0,
    mass_sigma: float = 0.8,
    value_spread: float = 1.0,
    sens_sigma: float = 0.5,
    mean_like_frac: float = 0.4,
) -> list[Block]:
    """Synthetic blocks; a fraction have centroids near the global mean
    (invisible to current output, exposed on append)."""
    rng = random.Random(seed)
    masses = [math.exp(rng.gauss(0.0, mass_sigma)) for _ in range(n_blocks)]
    total = sum(masses)
    masses = [m / total for m in masses]
    center = tuple(rng.gauss(0.0, 0.3) for _ in range(dim))
    blocks = []
    for i in range(n_blocks):
        scale = 0.08 if rng.random() < mean_like_frac else value_spread
        value = tuple(c + rng.gauss(0.0, scale) for c in center)
        sens = 0.4 * math.exp(rng.gauss(0.0, sens_sigma))
        blocks.append(Block(masses[i], value, sens))
    return blocks


def output_mean(blocks: list[Block]) -> tuple[float, ...]:
    dim = len(blocks[0].value)
    return tuple(sum(b.mass * b.value[d] for b in blocks) for d in range(dim))


def _dist2(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def coeff_current(blocks: list[Block]) -> list[float]:
    """Distortion coefficient A_i with current-output MSE ~ sum A_i 2^-b_i.

    Log-mass error delta_i moves the output by m_i delta_i (v_i - o_bar);
    value noise adds m_i^2 s_i^2 VALUE_NOISE^2 summed over coordinates.
    """
    mean = output_mean(blocks)
    dim = len(mean)
    out = []
    for b in blocks:
        lever = _dist2(b.value, mean)
        out.append(b.mass**2 * b.sensitivity**2 * (lever + VALUE_NOISE**2))
    return out


def coeff_partition(blocks: list[Block]) -> list[float]:
    """Coefficient for log-partition-mass error variance: sum P_i 2^-b_i."""
    return [(b.mass * b.sensitivity) ** 2 for b in blocks]


def coeff_future(
    blocks: list[Block], append_share: float, append_value: tuple[float, ...]
) -> list[float]:
    """Post-append output-MSE coefficient when appended exact tokens take
    `append_share` of total mass with centroid `append_value`.

    History is scaled by (1 - share); block i's mass error then levers
    against (v_i - o_future) instead of (v_i - o_bar), so mean-like blocks
    gain a lever of roughly |o_bar - append_value|.
    """
    mean = output_mean(blocks)
    dim = len(mean)
    future = tuple(
        (1.0 - append_share) * mean[d] + append_share * append_value[d]
        for d in range(dim)
    )
    scale = (1.0 - append_share) ** 2
    out = []
    for b in blocks:
        lever = _dist2(b.value, future)
        out.append(scale * b.mass**2 * b.sensitivity**2 * (lever + VALUE_NOISE**2))
    return out


def alloc_greedy(
    coeffs: list[float], total_bits: int, max_bits: int = 8, min_bits: int = 1
) -> list[int]:
    """Greedy marginal-gain integer allocation above a precision floor
    (optimal for convex curves D_i = A_i 2^-b_i up to the usual exchange
    argument).  The floor matters: a 0-bit block has log-mass error of
    order its full sensitivity, where the linearized distortion model --
    and any real codec -- breaks down."""
    bits = [min_bits] * len(coeffs)
    for _ in range(total_bits - min_bits * len(coeffs)):
        best, best_gain = -1, -1.0
        for i, a in enumerate(coeffs):
            if bits[i] >= max_bits:
                continue
            gain = a * 2.0 ** (-bits[i]) * 0.5
            if gain > best_gain:
                best, best_gain = i, gain
        if best < 0:
            break
        bits[best] += 1
    return bits


def alloc_uniform(n: int, total_bits: int) -> list[int]:
    base, rem = divmod(total_bits, n)
    return [base + (1 if i < rem else 0) for i in range(n)]


def distortion(coeffs: list[float], bits: list[int]) -> float:
    return sum(a * 2.0 ** (-b) for a, b in zip(coeffs, bits))


def strategy_bits(
    blocks: list[Block],
    total_bits: int,
    strategy: str,
    lam: float = 1.0,
    append_share: float = 0.3,
    append_value: tuple[float, ...] | None = None,
) -> list[int]:
    n = len(blocks)
    if strategy == "uniform":
        return alloc_uniform(n, total_bits)
    cur = coeff_current(blocks)
    if strategy == "current":
        return alloc_greedy(cur, total_bits)
    part = coeff_partition(blocks)
    if strategy == "partition":
        return alloc_greedy(part, total_bits)
    if strategy == "aod":
        mixed = [c + lam * p for c, p in zip(cur, part)]
        return alloc_greedy(mixed, total_bits)
    if strategy == "oracle":
        if append_value is None:
            raise ValueError("oracle needs append_value")
        return alloc_greedy(coeff_future(blocks, append_share, append_value), total_bits)
    raise ValueError(f"unknown strategy {strategy!r}")


def simulate(
    blocks: list[Block],
    bits: list[int],
    append_share: float = 0.0,
    append_value: tuple[float, ...] | None = None,
    trials: int = 400,
    seed: int = 1,
    correlated: float = 0.0,
) -> dict[str, float]:
    """Monte-Carlo current / post-append output MSE and log-partition error.

    `correlated` in [0, 1] mixes a shared log-mass bias across blocks
    (shared codebook) with independent per-block errors.
    """
    rng = random.Random(seed)
    dim = len(blocks[0].value)
    mean = output_mean(blocks)
    if append_value is None:
        append_value = tuple(0.0 for _ in range(dim))
    future = tuple(
        (1.0 - append_share) * mean[d] + append_share * append_value[d]
        for d in range(dim)
    )
    cur_mse = fut_mse = part_var = 0.0
    for _ in range(trials):
        shared = rng.gauss(0.0, 1.0)
        num = [0.0] * dim
        den = 0.0
        for b, bi in zip(blocks, bits):
            sd = b.sensitivity * 2.0 ** (-bi / 2.0)
            delta = sd * (
                math.sqrt(correlated) * shared
                + math.sqrt(1.0 - correlated) * rng.gauss(0.0, 1.0)
            )
            w = b.mass * math.exp(delta)
            den += w
            noise_sd = VALUE_NOISE * sd / math.sqrt(dim)
            for d in range(dim):
                num[d] += w * (b.value[d] + rng.gauss(0.0, noise_sd))
        out = [x / den for x in num]
        cur_mse += _dist2(tuple(out), mean)
        # Append exact tokens: history keeps weight den*(1-share) in true
        # units where true history mass is 1; appended mass is share/(1-share)
        # relative to true history, scaled the same way.
        app_mass = append_share / max(1.0 - append_share, 1e-12)
        tot = den + app_mass
        fut = tuple((num[d] + app_mass * append_value[d]) / tot for d in range(dim))
        fut_mse += _dist2(fut, future)
        part_var += math.log(den) ** 2
    return {
        "current_mse": cur_mse / trials,
        "future_mse": fut_mse / trials,
        "log_partition_var": part_var / trials,
    }


def common_scale_error(
    scale: float, append_share: float, lever: float
) -> float:
    """Exact output error when the whole history is mis-scaled by `scale`
    and appended tokens (centroid distance `lever` from history mean) take
    `append_share` of true total mass.  Zero at append_share 0 for any
    scale -- the invariance AOD exploits; grows with |log scale| after."""
    if append_share <= 0.0:
        return 0.0
    # True output: (1-s) o + s a.  Compressed: history numerator and mass
    # both scaled by c, appended exact mass s/(1-s) relative to history.
    s = append_share
    app = s / (1.0 - s)
    w_hist = scale / (scale + app)
    # error along (o - a): |w_hist - (1 - s)| * lever
    return abs(w_hist - (1.0 - s)) * lever


def implied_partition_share(kl_reduction: float) -> float:
    """Invert a reported KL reduction r from AOD-style allocation into the
    implied share of distortion that was partition-mass error invisible to
    current-output allocation, under the two-component model where current
    allocation leaves the partition component at uniform level and AOD
    removes the same fraction of it as of the visible component.

    With share p invisible, current distortion ~ (1-p) + p (unoptimized),
    AOD ~ (1-p) + p (1 - g) for allocation gain g; taking g = 0.5 (one bit
    of effective reallocation) gives r = p g / 1, so p = r / g = 2r.
    """
    if not 0.0 <= kl_reduction < 0.5:
        raise ValueError("kl_reduction out of model range")
    return 2.0 * kl_reduction
