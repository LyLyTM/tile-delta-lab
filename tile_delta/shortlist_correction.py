"""Shortlist-restricted serial correction (DSpruce-style).

DSpruce (arXiv:2612.25909) attaches a small recurrent head to a parallel
block drafter and updates scores only for the top-M candidate tokens,
leaving every other score unchanged.  Because the untouched tail does not
change, its maximum and normalization sum are precomputed once in
parallel, so the full-vocabulary distribution is preserved at a per-step
cost independent of vocabulary size -- unlike sequential heads that either
project across the whole vocabulary or renormalize inside a candidate set
and discard the rest.

This module isolates that mechanism on synthetic logits, no model:

* exactness: shortlist correction + precomputed tail (max, sum-exp) vs a
  brute-force full-vocabulary softmax -- they must agree to float noise;
* the price of the alternative the paper rejects: renormalizing inside
  the shortlist and discarding the tail (error = tail mass, exactly);
* the real limitation the abstract does not stress: a token outside the
  shortlist can never be promoted by the correction, however strongly the
  true conditional wants it (missed promotion);
* speculative-decoding acceptance: sum of min(p_target, q_draft) for the
  parallel draft, shortlist-renormalized draft, DSpruce draft and a
  full-vocabulary correction oracle, and the expected accepted length of
  a block;
* sampling: deciding shortlist-vs-tail is O(M), but naming a specific
  tail token is not -- the tail-hit probability is the fallback rate;
* operation accounting per serial step vs vocabulary size, shortlist
  size, block length and branch count, plus inversions of the reported
  acceptance length / speedup into implied per-token acceptance and
  fixed-cost share.

Everything is dependency-free pure Python.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


# --------------------------------------------------------------------------
# Synthetic logits
# --------------------------------------------------------------------------

def make_logits(vocab: int, spread: float = 1.0, seed: int = 0,
                noise: float = 0.3) -> list[float]:
    """Logits with a Zipf-like rank profile plus Gaussian noise, shuffled.

    Rank r (0-based) gets ``-spread * log(r + 1)`` before noise, so
    ``spread`` is an inverse-temperature-like knob: larger spread, sharper
    distribution, lighter tail.
    """
    if vocab <= 0:
        raise ValueError("vocab must be positive")
    rng = random.Random(seed)
    logits = [-spread * math.log(r + 1) + rng.gauss(0.0, noise)
              for r in range(vocab)]
    rng.shuffle(logits)
    return logits


def softmax(logits: list[float]) -> list[float]:
    """Brute-force full-vocabulary softmax (the oracle)."""
    if not logits:
        raise ValueError("logits must be non-empty")
    top = max(logits)
    exps = [math.exp(z - top) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]


def top_m(logits: list[float], m: int) -> list[int]:
    """Indices of the ``m`` largest logits, best first."""
    if m <= 0:
        raise ValueError("m must be positive")
    order = sorted(range(len(logits)), key=lambda i: logits[i], reverse=True)
    return order[:m]


# --------------------------------------------------------------------------
# DSpruce mechanism: correct the shortlist, precompute the tail
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class TailStats:
    """Precomputed tail summary: max logit and sum of exp(z - max)."""
    max_logit: float
    sum_exp: float
    count: int


def tail_stats(logits: list[float], shortlist: list[int]) -> TailStats:
    """Max + normalization sum of everything outside ``shortlist``.

    This is the one parallel precomputation DSpruce amortizes over every
    serial step and branch: it is computed once from the base logits and
    stays valid while only shortlist scores move.
    """
    keep = set(shortlist)
    tail = [z for i, z in enumerate(logits) if i not in keep]
    if not tail:
        return TailStats(max_logit=-math.inf, sum_exp=0.0, count=0)
    top = max(tail)
    return TailStats(max_logit=top,
                     sum_exp=sum(math.exp(z - top) for z in tail),
                     count=len(tail))


def dspruce_probs(logits: list[float], shortlist: list[int],
                  deltas: dict[int, float]) -> list[float]:
    """Full distribution after correcting only shortlist scores.

    Computed the DSpruce way: the denominator combines the corrected
    shortlist exponentials with the precomputed tail sum, rescaled to a
    common reference.  Returns the full probability vector only so tests
    and benchmarks can compare against the oracle; the per-step work
    that matters (denominator, shortlist probabilities, tail mass) is
    O(M), independent of vocabulary size.
    """
    stats = tail_stats(logits, shortlist)
    corrected = {i: logits[i] + deltas.get(i, 0.0) for i in shortlist}
    ref = max([stats.max_logit] + list(corrected.values()))
    short_exp = {i: math.exp(z - ref) for i, z in corrected.items()}
    tail_exp_total = (stats.sum_exp * math.exp(stats.max_logit - ref)
                      if stats.count else 0.0)
    denom = sum(short_exp.values()) + tail_exp_total
    probs = [0.0] * len(logits)
    for i, e in short_exp.items():
        probs[i] = e / denom
    if stats.count:
        keep = set(shortlist)
        for i, z in enumerate(logits):
            if i not in keep:
                probs[i] = math.exp(z - ref) / denom
    return probs


def shortlist_renorm_probs(logits: list[float], shortlist: list[int],
                           deltas: dict[int, float]) -> list[float]:
    """The rejected alternative: renormalize inside the shortlist only.

    Every tail token gets probability zero; the discarded mass is exactly
    the tail mass of the true corrected distribution.
    """
    corrected = [logits[i] + deltas.get(i, 0.0) for i in shortlist]
    inner = softmax(corrected)
    probs = [0.0] * len(logits)
    for i, p in zip(shortlist, inner):
        probs[i] = p
    return probs


def full_correction_probs(logits: list[float],
                          deltas: dict[int, float]) -> list[float]:
    """Oracle: the true conditional correction applied to every token."""
    return softmax([z + deltas.get(i, 0.0) for i, z in enumerate(logits)])


def tail_mass(probs: list[float], shortlist: list[int]) -> float:
    keep = set(shortlist)
    return sum(p for i, p in enumerate(probs) if i not in keep)


def kl_divergence(p: list[float], q: list[float]) -> float:
    """KL(p || q); infinite if q kills a token p keeps."""
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0.0:
            if qi <= 0.0:
                return math.inf
            total += pi * math.log(pi / qi)
    return total


def total_variation(p: list[float], q: list[float]) -> float:
    return 0.5 * sum(abs(pi - qi) for pi, qi in zip(p, q))


def argmax(values: list[float]) -> int:
    return max(range(len(values)), key=lambda i: values[i])


# --------------------------------------------------------------------------
# Missed promotion: what a shortlist can never fix
# --------------------------------------------------------------------------

def promotion_outcome(logits: list[float], m: int, target_rank: int,
                      boost: float) -> dict:
    """Boost the token at base ``target_rank`` by ``boost`` in the truth.

    Returns whether the full-correction oracle makes it argmax, whether
    DSpruce (shortlist = base top-M) can, and both probabilities.  If the
    token starts outside the shortlist its DSpruce probability can only
    shrink as shortlist rivals are corrected up -- the correction channel
    simply does not reach it.
    """
    order = top_m(logits, len(logits))
    token = order[target_rank]
    shortlist = order[:m]
    deltas = {token: boost}
    oracle = full_correction_probs(logits, deltas)
    restricted = dspruce_probs(
        logits, shortlist,
        {i: d for i, d in deltas.items() if i in set(shortlist)})
    return {
        "token": token,
        "in_shortlist": token in set(shortlist),
        "oracle_argmax": argmax(oracle) == token,
        "dspruce_argmax": argmax(restricted) == token,
        "oracle_prob": oracle[token],
        "dspruce_prob": restricted[token],
    }


# --------------------------------------------------------------------------
# Speculative-decoding acceptance
# --------------------------------------------------------------------------

def acceptance_prob(p_target: list[float], q_draft: list[float]) -> float:
    """Per-token acceptance probability sum_i min(p_i, q_i) = 1 - TV."""
    return sum(min(pi, qi) for pi, qi in zip(p_target, q_draft))


def expected_accepted(alphas: list[float]) -> float:
    """Expected accepted tokens in a block with per-position acceptance.

    E = sum_{k>=1} prod_{j<k} alpha_j  (the bonus token from the target
    is not counted).
    """
    total = 0.0
    survival = 1.0
    for alpha in alphas:
        survival *= alpha
        total += survival
    return total


def implied_alpha(mean_length: float, block: int) -> float:
    """Constant per-token acceptance implying a mean accepted length.

    Inverts E = alpha (1 - alpha^block) / (1 - alpha) by bisection.
    """
    if block <= 0 or mean_length < 0:
        raise ValueError("block must be positive, mean_length >= 0")
    if mean_length >= block:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if expected_accepted([mid] * block) < mean_length:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------
# Sampling and cost accounting
# --------------------------------------------------------------------------

def tail_hit_probability(probs: list[float], shortlist: list[int]) -> float:
    """Probability an exact sample lands in the tail.

    Deciding shortlist-vs-tail from the precomputed tail sum is O(M);
    naming the specific tail token then needs extra work (a scan, an
    alias table, or a fallback projection), so this is the fallback
    rate of exact sampling.
    """
    return tail_mass(probs, shortlist)


def step_ops(vocab: int, m: int, block: int, branches: int = 1) -> dict:
    """Scalar-op accounting for one block of serial correction steps.

    * ``full``: every step projects/softmaxes over the whole vocabulary.
    * ``dspruce``: one parallel O(V) tail precomputation per position,
      shared across branches, plus O(M) per step per branch.
    * ``renorm``: O(M) per step, no precomputation, tail discarded.
    Counts are per drafted position, all branches included.
    """
    if min(vocab, m, block, branches) <= 0:
        raise ValueError("all sizes must be positive")
    return {
        "full": block * branches * vocab,
        "dspruce": vocab + block * branches * m,
        "renorm": block * branches * m,
    }


def implied_fixed_fraction(speedup: float, work_ratio: float) -> float:
    """Fixed-cost share implied by a speedup at a given work ratio.

    speedup = 1 / (f + (1 - f) * work_ratio)  =>  solve for f.
    """
    if speedup <= 0 or not 0.0 <= work_ratio < 1.0:
        raise ValueError("need speedup > 0 and 0 <= work_ratio < 1")
    return (1.0 / speedup - work_ratio) / (1.0 - work_ratio)


def zipf_tail_mass(vocab: int, m: int, spread: float) -> float:
    """Closed-form tail mass of the noiseless rank profile.

    p_r proportional to (r+1)^-spread; tail = ranks m..vocab-1.
    """
    if vocab <= 0 or m < 0 or m > vocab:
        raise ValueError("need 0 <= m <= vocab")
    weights = [(r + 1) ** (-spread) for r in range(vocab)]
    return sum(weights[m:]) / sum(weights)
