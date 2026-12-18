"""Calibration and abstention for a decision model that returns probabilities.

Simulation of the mechanism behind NVIDIA Nemotron 3.5 Decision 8B
(model card, released 2026-12-15): a non-generative model takes a state, a
question and a set of options, and returns a probability per option in one
forward pass.  Two attention layouts are offered -- an accuracy layout where
each question re-reads the state, and a throughput layout where the state is
encoded once and shared across questions (the state never sees the question,
so predictions can change).  The vendor reports speed; whether the returned
probabilities are *calibrated* -- usable as probabilities for abstention and
cost-sensitive routing -- is left to the user.

This module isolates that question with a synthetic decision problem whose
true posterior is known.  A state is a latent vector ``z``; each question
focuses on a sparse subset of its coordinates and each option has a
prototype, giving true utilities ``u_k``; the label is sampled from
``softmax(u / T_true)``.  Two mock routers read the state:

- separate (accuracy layout): scores = utilities + small per-question noise;
- shared (throughput layout): the state is first compressed through a
  rank-``b`` projection chosen without seeing the question, utilities are
  recomputed from the compressed state, plus a state noise that is *common*
  to every question about that state.

On top of that we measure:

- accuracy / Brier / NLL / ECE of separate vs shared as the bottleneck
  shrinks, against an analytic attention-cost model for Q questions;
- over/under-confidence (scores scaled by a constant) and whether one
  temperature fitted on validation data repairs calibration without
  touching ranking;
- abstention: coverage vs selective accuracy, the cost-optimal threshold
  ``p > 1 - C_abstain / C_error``, and how miscalibration silently moves
  the effective threshold;
- how a fixed max-probability threshold collapses as the option count K
  grows, vs entropy/margin criteria;
- correlated errors: the shared layout's common state noise makes the
  questions about one state fail together (batch-accuracy variance,
  P(all wrong)), which per-question accuracy hides;
- position bias (a bonus for option 0) and permutation averaging as a fix.

Everything is pure Python and deterministic per seed.  Numbers measure the
calibration/abstention mechanism, not the quality of any real model.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


# ------------------------------------------------------------------- config


@dataclass
class DecisionConfig:
    dim: int = 24          # latent state dimension
    options: int = 4       # K options per question
    focus: int = 6         # coordinates each question cares about
    utility_scale: float = 1.6
    true_temperature: float = 1.0
    separate_noise: float = 0.15   # per-question score noise, accuracy layout
    shared_noise: float = 0.15     # per-question score noise, throughput layout
    state_noise: float = 0.35      # common state-encoding noise, shared layout


@dataclass
class Question:
    """One question about one state, with its true utilities and label."""

    utilities: list[float]
    label: int
    focus: list[int]              # coordinates the question reads
    prototypes: list[list[float]]  # per-option prototype over focus coords


@dataclass
class Case:
    """A state plus the questions asked about it."""

    state: list[float]
    questions: list[Question]


def _gauss(rng: random.Random) -> float:
    return rng.gauss(0.0, 1.0)


def make_case(rng: random.Random, cfg: DecisionConfig, n_questions: int) -> Case:
    state = [_gauss(rng) for _ in range(cfg.dim)]
    questions = []
    for _ in range(n_questions):
        focus = sorted(rng.sample(range(cfg.dim), cfg.focus))
        prototypes = [
            [_gauss(rng) / math.sqrt(cfg.focus) for _ in range(cfg.focus)]
            for _ in range(cfg.options)
        ]
        utilities = [
            cfg.utility_scale
            * sum(p[j] * state[focus[j]] for j in range(cfg.focus))
            for p in prototypes
        ]
        probs = softmax([u / cfg.true_temperature for u in utilities])
        label = _sample(rng, probs)
        questions.append(Question(utilities, label, focus, prototypes))
    return Case(state, questions)


def _sample(rng: random.Random, probs: list[float]) -> int:
    r = rng.random()
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if r < acc:
            return i
    return len(probs) - 1


def softmax(scores: list[float]) -> list[float]:
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


# ------------------------------------------------------------------ routers


def make_projection(rng: random.Random, dim: int, rank: int) -> list[list[float]]:
    """Orthonormal basis (rank x dim) for the shared state bottleneck."""
    basis: list[list[float]] = []
    while len(basis) < rank:
        v = [_gauss(rng) for _ in range(dim)]
        for b in basis:
            d = sum(v[i] * b[i] for i in range(dim))
            v = [v[i] - d * b[i] for i in range(dim)]
        norm = math.sqrt(sum(x * x for x in v))
        if norm < 1e-9:
            continue
        basis.append([x / norm for x in v])
    return basis


def compress_state(state: list[float], basis: list[list[float]]) -> list[float]:
    """Project the state onto the bottleneck subspace (rank = len(basis))."""
    out = [0.0] * len(state)
    for b in basis:
        d = sum(state[i] * b[i] for i in range(len(state)))
        for i in range(len(state)):
            out[i] += d * b[i]
    return out


def utilities_from_state(
    state: list[float], question: Question, cfg: DecisionConfig
) -> list[float]:
    return [
        cfg.utility_scale
        * sum(p[j] * state[question.focus[j]] for j in range(cfg.focus))
        for p in question.prototypes
    ]


def route_separate(
    rng: random.Random, case: Case, cfg: DecisionConfig,
    scale: float = 1.0, position_bias: float = 0.0,
) -> list[list[float]]:
    """Accuracy layout: each question re-reads the full state."""
    out = []
    for q in case.questions:
        scores = [
            scale * (u + cfg.separate_noise * _gauss(rng))
            for u in q.utilities
        ]
        scores[0] += position_bias
        out.append(softmax(scores))
    return out


def route_shared(
    rng: random.Random, case: Case, cfg: DecisionConfig,
    basis: list[list[float]], scale: float = 1.0, position_bias: float = 0.0,
    common_noise: bool = True,
) -> list[list[float]]:
    """Throughput layout: state encoded once (compressed + common noise)."""
    encoded = compress_state(case.state, basis)
    if common_noise and cfg.state_noise > 0:
        encoded = [x + cfg.state_noise * _gauss(rng) for x in encoded]
    out = []
    for q in case.questions:
        utils = utilities_from_state(encoded, q, cfg)
        scores = [
            scale * (u + cfg.shared_noise * _gauss(rng)) for u in utils
        ]
        scores[0] += position_bias
        out.append(softmax(scores))
    return out


def route_permutation_averaged(
    rng: random.Random, case: Case, cfg: DecisionConfig,
    position_bias: float,
) -> list[list[float]]:
    """Separate layout averaged over all cyclic shifts of the option order.

    The position bonus always lands on whichever option sits first, so
    averaging the un-shifted probabilities cancels it exactly in expectation
    over the noise-free part.
    """
    out = []
    k = cfg.options
    for q in case.questions:
        acc = [0.0] * k
        for shift in range(k):
            scores = [0.0] * k
            for i in range(k):
                scores[i] = q.utilities[(i + shift) % k] \
                    + cfg.separate_noise * _gauss(rng)
            scores[0] += position_bias
            probs = softmax(scores)
            for i in range(k):
                acc[(i + shift) % k] += probs[i] / k
        out.append(acc)
    return out


# ------------------------------------------------------------------ metrics


@dataclass
class DecisionMetrics:
    n: int
    accuracy: float
    brier: float       # multiclass Brier: mean sum_k (p_k - 1[k=label])^2
    nll: float
    ece: float         # expected calibration error on max-prob, 10 bins
    mean_max_prob: float


def evaluate(probs_list: list[list[float]], labels: list[int]) -> DecisionMetrics:
    n = len(labels)
    correct = 0
    brier = 0.0
    nll = 0.0
    max_prob_sum = 0.0
    bins = [[0, 0.0, 0] for _ in range(10)]  # count, conf sum, correct
    for probs, label in zip(probs_list, labels):
        pred = max(range(len(probs)), key=lambda i: probs[i])
        hit = 1 if pred == label else 0
        correct += hit
        brier += sum(
            (p - (1.0 if i == label else 0.0)) ** 2
            for i, p in enumerate(probs)
        )
        nll += -math.log(max(probs[label], 1e-12))
        conf = probs[pred]
        max_prob_sum += conf
        b = min(int(conf * 10), 9)
        bins[b][0] += 1
        bins[b][1] += conf
        bins[b][2] += hit
    ece = 0.0
    for count, conf_sum, hits in bins:
        if count:
            ece += (count / n) * abs(conf_sum / count - hits / count)
    return DecisionMetrics(
        n=n,
        accuracy=correct / n,
        brier=brier / n,
        nll=nll / n,
        ece=ece,
        mean_max_prob=max_prob_sum / n,
    )


def fit_temperature(
    scores_list: list[list[float]], labels: list[int],
    lo: float = 0.05, hi: float = 20.0, iterations: int = 60,
) -> float:
    """Temperature minimising NLL of softmax(scores / T), golden-section."""
    def nll(temp: float) -> float:
        total = 0.0
        for scores, label in zip(scores_list, labels):
            probs = softmax([s / temp for s in scores])
            total += -math.log(max(probs[label], 1e-12))
        return total / len(labels)

    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - inv_phi * (b - a)
    d = a + inv_phi * (b - a)
    for _ in range(iterations):
        if nll(c) < nll(d):
            b, d = d, c
            c = b - inv_phi * (b - a)
        else:
            a, c = c, d
            d = a + inv_phi * (b - a)
    return (a + b) / 2.0


def apply_temperature(
    probs_list: list[list[float]], temperature: float
) -> list[list[float]]:
    """Re-temperature probabilities via their log-scores."""
    return [
        softmax([math.log(max(p, 1e-12)) / temperature for p in probs])
        for probs in probs_list
    ]


# --------------------------------------------------------------- abstention


@dataclass
class AbstainMetrics:
    coverage: float          # fraction answered
    selective_accuracy: float  # accuracy on answered (0 if none)
    expected_cost: float     # per question: error*C_err + abstain*C_abs


def abstain_metrics(
    probs_list: list[list[float]], labels: list[int], threshold: float,
    cost_error: float = 1.0, cost_abstain: float = 0.2,
) -> AbstainMetrics:
    answered = 0
    correct = 0
    cost = 0.0
    for probs, label in zip(probs_list, labels):
        pred = max(range(len(probs)), key=lambda i: probs[i])
        if probs[pred] >= threshold:
            answered += 1
            if pred == label:
                correct += 1
            else:
                cost += cost_error
        else:
            cost += cost_abstain
    n = len(labels)
    return AbstainMetrics(
        coverage=answered / n,
        selective_accuracy=(correct / answered) if answered else 0.0,
        expected_cost=cost / n,
    )


def optimal_threshold(cost_error: float, cost_abstain: float) -> float:
    """Predict iff (1-p)*C_error <= C_abstain, i.e. p >= 1 - C_abs/C_err."""
    if cost_error <= 0:
        raise ValueError("cost_error must be positive")
    return max(0.0, 1.0 - cost_abstain / cost_error)


def entropy(probs: list[float]) -> float:
    return -sum(p * math.log(p) for p in probs if p > 0)


def margin(probs: list[float]) -> float:
    top = sorted(probs, reverse=True)
    return top[0] - top[1] if len(top) > 1 else top[0]


def abstain_by_score(
    probs_list: list[list[float]], labels: list[int],
    score_fn, threshold: float, higher_is_confident: bool = True,
) -> AbstainMetrics:
    """Abstain by an arbitrary confidence score (entropy, margin, ...)."""
    answered = 0
    correct = 0
    for probs, label in zip(probs_list, labels):
        s = score_fn(probs)
        keep = s >= threshold if higher_is_confident else s <= threshold
        if keep:
            answered += 1
            pred = max(range(len(probs)), key=lambda i: probs[i])
            if pred == label:
                correct += 1
    n = len(labels)
    return AbstainMetrics(
        coverage=answered / n,
        selective_accuracy=(correct / answered) if answered else 0.0,
        expected_cost=0.0,
    )


# --------------------------------------------------------------------- cost


def attention_cost(
    state_tokens: int, question_tokens: int, n_questions: int, shared: bool
) -> float:
    """Quadratic-attention token-pair cost of the two layouts.

    Separate: each question attends over state+question from scratch.
    Shared: the state is encoded once; each question then cross-attends to
    the cached state encoding (question x state pairs) plus its own tokens.
    """
    s, q = state_tokens, question_tokens
    if shared:
        return float(s * s + n_questions * (q * s + q * q))
    return float(n_questions * (s + q) * (s + q))
