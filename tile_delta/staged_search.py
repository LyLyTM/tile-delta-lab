"""Staged inference-time search with multi-sample feedback
(Inference-Scaling-style, arXiv:2612.27736, 17/12/2026).

The paper organises generation into stages: each stage explores
candidate prefixes in parallel, scores prefixes by completing them
(base completions) and pruning weak branches mid-way, and retains one
scored complete response so strong continuations never have to be
rediscovered from scratch.  It uses only whole-response scores
(verifier / reward model / internal signal), and the authors report
beating Best-of-N, Beam Search and Suffix MH on seven math, coding
and science benchmarks with open models from 1.5B to 35B, gaining up
to 18.3 percentage points on competition math from internal signals
alone.

This module simulates that mechanism on a synthetic reasoning tree
whose ground truth is known.  A response is a path through ``stages``
segments; each prefix carries a latent quality ``q`` (standard normal
marginally, correlated ``persistence`` between parent and child).  A
complete response with latent quality ``y`` is correct with
probability ``sigmoid(slope * y + bias)`` and is observed through a
noisy reward score ``y + reward_noise * eps``.  Completing a prefix
at stage ``s`` draws ``y`` correlated with the prefix quality, more
strongly the later the stage: early prefixes only weakly determine
the outcome, which is exactly the regime where mid-way pruning can
both save compute and throw away the winning branch.

Three strategies spend the same currency -- generated segments:

* Best-of-N: ``n`` independent complete responses, keep the best
  reward score.  Feedback arrives only at the end.
* Beam search: keep ``width`` prefixes per stage, ranked by a cheap
  internal prefix signal whose correlation with true quality is
  ``signal_corr`` (1 = perfectly aligned, 0 = style only, negative =
  deceptive prefixes that look good and finish badly).
* Staged search: from the retained prefix, expand ``width`` children,
  score each with ``completions`` base completions (each completion
  costs the remaining segments), keep the best-scoring child, and
  retain the best complete response seen anywhere as an anchor.  The
  final answer is the better-scored of the anchor and the last
  stage's completions; ``anchor=False`` ablates the retained response
  and exposes multi-stage drift.

Pure Python, no dependencies.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace


# ------------------------------------------------------------------ config

@dataclass(frozen=True)
class SearchConfig:
    stages: int = 4            # segments per complete response
    slope: float = 1.6         # latent quality -> correctness logit
    bias: float = -0.8         # base difficulty
    persistence: float = 0.7   # parent/child latent-quality correlation
    reward_noise: float = 0.5  # sd of noise on whole-response scores
    signal_noise: float = 0.5  # sd of noise on the internal prefix signal
    signal_corr: float = 0.7   # alignment of the internal prefix signal

    def __post_init__(self):
        if self.stages < 1:
            raise ValueError("stages must be >= 1")
        if not -1.0 < self.persistence < 1.0:
            raise ValueError("persistence must be in (-1, 1)")
        if not -1.0 <= self.signal_corr <= 1.0:
            raise ValueError("signal_corr must be in [-1, 1]")
        if self.reward_noise < 0 or self.signal_noise < 0:
            raise ValueError("noise levels must be >= 0")


@dataclass
class SearchResult:
    correct: bool
    tokens: int                # generated segments, the budget currency
    completions: int = 0       # complete responses scored along the way
    any_correct: bool = False  # pass@completions (oracle selection)
    prune_errors: int = 0      # stages where the true-best child was cut
    prune_stages: int = 0
    p_regret: float = 0.0      # sum of true-value gaps of pruned choices
    anchor_used: bool = False  # final answer came from an earlier stage
    anchor_correct: bool = False
    final_correct: bool = False


# ------------------------------------------------------------------- model

def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def child_quality(rng: random.Random, q_parent: float | None,
                  cfg: SearchConfig) -> float:
    """Child latent quality; ``None`` parent = first segment, whose
    quality is standard normal so every stage keeps unit marginal
    variance at any persistence."""
    if q_parent is None:
        return rng.gauss(0.0, 1.0)
    rho = cfg.persistence
    return rho * q_parent + math.sqrt(1.0 - rho * rho) * rng.gauss(0.0, 1.0)


def _completion_corr(stage: int, cfg: SearchConfig) -> float:
    """Correlation between a stage-``stage`` prefix and the latent
    quality of a random completion of it."""
    if stage >= cfg.stages:
        return 1.0
    return math.sqrt(stage / cfg.stages)


def complete_from_prefix(rng: random.Random, q: float, stage: int,
                         cfg: SearchConfig) -> tuple[bool, float]:
    """One base completion: returns (correct, observed reward score)."""
    rho_c = _completion_corr(stage, cfg)
    y = rho_c * q + math.sqrt(max(0.0, 1.0 - rho_c * rho_c)) * rng.gauss(0.0, 1.0)
    correct = rng.random() < sigmoid(cfg.slope * y + cfg.bias)
    score = y + cfg.reward_noise * rng.gauss(0.0, 1.0)
    return correct, score


def true_prefix_value(q: float, stage: int, cfg: SearchConfig) -> float:
    """P(random completion of this prefix is correct), probit approx."""
    rho_c = _completion_corr(stage, cfg)
    var = cfg.slope ** 2 * (1.0 - rho_c * rho_c)
    return sigmoid((cfg.slope * rho_c * q + cfg.bias)
                   / math.sqrt(1.0 + math.pi / 8.0 * var))


def expected_single_accuracy(cfg: SearchConfig) -> float:
    """E[sigmoid(slope*y + bias)] for y ~ N(0, 1), numeric integral."""
    total, weight = 0.0, 0.0
    for i in range(-600, 601):
        y = i / 100.0
        w = math.exp(-0.5 * y * y)
        total += w * sigmoid(cfg.slope * y + cfg.bias)
        weight += w
    return total / weight


def internal_signal(rng: random.Random, q: float,
                    cfg: SearchConfig) -> float:
    """Cheap prefix score: aligned part + style part + noise."""
    k = cfg.signal_corr
    style = math.sqrt(max(0.0, 1.0 - k * k)) * rng.gauss(0.0, 1.0)
    return k * q + style + cfg.signal_noise * rng.gauss(0.0, 1.0)


# ------------------------------------------------------------ token budgets

def bon_tokens(cfg: SearchConfig, n: int) -> int:
    return n * cfg.stages


def beam_tokens(cfg: SearchConfig, width: int, branch: int) -> int:
    # First stage expands the single root; later stages expand `width`.
    if cfg.stages == 1:
        return branch
    return branch + (cfg.stages - 1) * width * branch


def staged_tokens(cfg: SearchConfig, width: int, completions: int) -> int:
    """Segments generated by staged search: child segments plus the
    remaining-length cost of every base completion."""
    total = 0
    for stage in range(1, cfg.stages + 1):
        total += width
        total += width * completions * (cfg.stages - stage)
    return total


def scoring_share(cfg: SearchConfig, width: int, completions: int) -> float:
    """Fraction of the staged budget spent scoring prefixes (base
    completions) rather than exploring new segments."""
    total = staged_tokens(cfg, width, completions)
    explore = width * cfg.stages
    return (total - explore) / total


# --------------------------------------------------------------- strategies

def best_of_n(rng: random.Random, cfg: SearchConfig, n: int) -> SearchResult:
    if n < 1:
        raise ValueError("n must be >= 1")
    best: tuple[bool, float] | None = None
    any_correct = False
    for _ in range(n):
        q = None
        for _stage in range(cfg.stages):
            q = child_quality(rng, q, cfg)
        correct, score = complete_from_prefix(rng, q, cfg.stages, cfg)
        any_correct = any_correct or correct
        if best is None or score > best[1]:
            best = (correct, score)
    assert best is not None
    return SearchResult(correct=best[0], tokens=bon_tokens(cfg, n),
                        completions=n, any_correct=any_correct,
                        final_correct=best[0])


def beam_search(rng: random.Random, cfg: SearchConfig, width: int,
                branch: int, signal: str = "internal") -> SearchResult:
    if width < 1 or branch < 1:
        raise ValueError("width and branch must be >= 1")
    if signal not in ("internal", "oracle"):
        raise ValueError("signal must be 'internal' or 'oracle'")
    prefixes: list[float | None] = [None]
    for stage in range(1, cfg.stages + 1):
        children = [child_quality(rng, q, cfg)
                    for q in prefixes for _ in range(branch)]
        if stage == cfg.stages:
            scored = [complete_from_prefix(rng, q, stage, cfg)
                      for q in children]
            best = max(scored, key=lambda t: t[1])
            return SearchResult(
                correct=best[0], tokens=beam_tokens(cfg, width, branch),
                completions=len(scored),
                any_correct=any(c for c, _s in scored),
                final_correct=best[0])
        if signal == "oracle":
            children.sort(key=lambda q: -true_prefix_value(q, stage, cfg))
        else:
            children.sort(key=lambda q: -internal_signal(rng, q, cfg))
        prefixes = children[:width]
    raise AssertionError("unreachable")


def staged_search(rng: random.Random, cfg: SearchConfig, width: int,
                  completions: int, anchor: bool = True) -> SearchResult:
    if width < 1 or completions < 1:
        raise ValueError("width and completions must be >= 1")
    q_current: float | None = None
    best_anchor: tuple[bool, float, int] | None = None  # correct, score, stage
    final_best: tuple[bool, float] | None = None
    any_correct = False
    prune_errors = prune_stages = 0
    p_regret = 0.0
    total_completions = 0
    for stage in range(1, cfg.stages + 1):
        children = [child_quality(rng, q_current, cfg) for _ in range(width)]
        mean_scores = []
        for q in children:
            scores = []
            for _ in range(completions):
                correct, score = complete_from_prefix(rng, q, stage, cfg)
                total_completions += 1
                any_correct = any_correct or correct
                scores.append(score)
                if best_anchor is None or score > best_anchor[1]:
                    best_anchor = (correct, score, stage)
                if stage == cfg.stages and (final_best is None
                                            or score > final_best[1]):
                    final_best = (correct, score)
            mean_scores.append(sum(scores) / len(scores))
        chosen = max(range(width), key=lambda i: mean_scores[i])
        if stage < cfg.stages:
            values = [true_prefix_value(q, stage, cfg) for q in children]
            prune_stages += 1
            if chosen != max(range(width), key=lambda i: values[i]):
                prune_errors += 1
            p_regret += max(values) - values[chosen]
        q_current = children[chosen]
    assert best_anchor is not None and final_best is not None
    anchor_used = bool(anchor and best_anchor[2] < cfg.stages
                       and best_anchor[1] >= final_best[1])
    correct = best_anchor[0] if (anchor and best_anchor[1] >= final_best[1]) \
        else final_best[0]
    return SearchResult(
        correct=correct, tokens=staged_tokens(cfg, width, completions),
        completions=total_completions, any_correct=any_correct,
        prune_errors=prune_errors, prune_stages=prune_stages,
        p_regret=p_regret, anchor_used=anchor_used,
        anchor_correct=best_anchor[0], final_correct=final_best[0])


# --------------------------------------------------------------- evaluation

def evaluate(strategy, problems: int = 600, seed: int = 0) -> dict:
    """Run ``strategy(rng) -> SearchResult`` on independent problems."""
    rng = random.Random(seed)
    results = [strategy(rng) for _ in range(problems)]
    n = len(results)
    prune_stages = sum(r.prune_stages for r in results)
    return {
        "accuracy": sum(r.correct for r in results) / n,
        "tokens": sum(r.tokens for r in results) / n,
        "completions": sum(r.completions for r in results) / n,
        "pass_at": sum(r.any_correct for r in results) / n,
        "prune_error_rate": (sum(r.prune_errors for r in results)
                             / prune_stages) if prune_stages else 0.0,
        "p_regret_per_stage": (sum(r.p_regret for r in results)
                               / prune_stages) if prune_stages else 0.0,
        "anchor_used": sum(r.anchor_used for r in results) / n,
        "anchor_correct": sum(r.anchor_correct for r in results) / n,
        "final_correct": sum(r.final_correct for r in results) / n,
    }


def with_cfg(cfg: SearchConfig, **changes) -> SearchConfig:
    return replace(cfg, **changes)
