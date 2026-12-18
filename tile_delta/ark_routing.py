"""Per-token kernel routing between KV cache and recurrent state (Ark-style).

Attention Routing Kernels (Ark, arXiv:2612.06276, "Not Every Token
Deserves Softmax") chooses the attention kernel separately for each
token, in every layer and KV group: a learned router sends each token
to exactly one of two memories -- tokens that need the exponential
kernel stay in a KV cache, the rest are folded into a fixed-size
recurrent (linear-attention) state -- and every query reads both.
Reported: 400M--2B models competitive with Transformers while storing
about 90% less memory (25--53% less than softmax/linear hybrids), and
at 64K context the 2B model decodes 1.8x faster than a GLA hybrid and
3.8x faster than FlashAttention-4.

This module isolates the routing mechanism on synthetic associative
streams with ground truth.  A small fraction of tokens are *needles*:
unique random keys with random signed values, queried at the end --
exact recall needs the exponential kernel.  The rest are *filler*:
keys clustered around a few prototypes whose value is shared, so an
aggregate linear state captures them well.  Routers decide which
``retain_frac`` of tokens stay in the KV cache; the rest fold into a
linear state ``S = sum k v`` (the linear kernel itself).  A query reads both memories and mixes the softmax
readout with the linear readout (fixed weight ``gamma``, or gated by
the best retained cosine).

Routers compared on identical streams at identical retained fraction,
which separates the value of *routing* from the value of merely
*shrinking the cache*:

* ``full``     -- everything in KV (softmax baseline);
* ``linear``   -- everything folded (linear-attention baseline);
* ``oracle``   -- needles retained first (router upper bound);
* ``learned``  -- score = is_needle + Gaussian noise (router quality
  knob; noise 0 is the oracle, large noise is random);
* ``novelty``  -- unsupervised: distance to leader-cluster centers
  built from a prefix of the stream;
* ``random``   -- uniform retained subset (cache shrink, no routing);
* ``recency``  -- last tokens retained (sliding window);
* ``anti``     -- filler retained first (router exactly backwards).

Measured: needle recall (sign accuracy), filler aggregate accuracy,
fraction of needles the router actually retained, memory fraction
(KV ``2d`` per retained token + ``d^2 + d`` state, vs ``2dN`` full),
and decode ops fraction per query.  Closed forms invert the published
90%-less-memory and 3.8x/1.8x decode numbers into implied retained
fractions, and a per-layer model prices routing per layer/KV group
versus routing per token (union over layers).

Pure Python, no dependencies.  This is a mechanism model, not a
trained model: keys are prototypes, values are signs, and the router
is a score, not a network.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

ROUTERS = ("full", "linear", "oracle", "learned", "novelty",
           "random", "recency", "anti")


@dataclass(frozen=True)
class ArkConfig:
    n_tokens: int = 1600
    dim: int = 32
    needle_frac: float = 0.05     # unique-key tokens queried at the end
    n_protos: int = 24            # filler prototype clusters
    proto_noise: float = 0.12     # filler key = normalize(proto + noise*g)
    beta: float = 10.0            # softmax inverse temperature on cosine
    retain_frac: float = 0.10     # KV budget as a fraction of tokens
    router_noise: float = 0.5     # learned-router score noise sigma
    gamma: float = 0.7            # mix weight on the softmax readout
    gate_cos: float = 0.6         # gated mix: trust softmax above this
    gated: bool = False           # mix by gate instead of fixed gamma
    max_queries: int = 160        # cap needle queries per evaluation


@dataclass(frozen=True)
class Token:
    key: tuple
    value: float
    is_needle: bool
    proto: int                    # -1 for needles


@dataclass(frozen=True)
class Metrics:
    needle_acc: float
    needle_margin: float          # mean value * prediction, in [-1, 1]
    filler_acc: float
    retained_frac: float
    needle_retained: float        # fraction of needles kept in KV
    memory_frac: float            # vs full KV cache
    decode_frac: float            # per-query ops vs full softmax


# ---------------------------------------------------------------- stream

def _unit(vec):
    n = math.sqrt(sum(x * x for x in vec)) or 1.0
    return tuple(x / n for x in vec)


def generate_stream(cfg: ArkConfig, seed: int):
    """Return (tokens, proto_keys, proto_values) for one seed."""
    rng = random.Random(seed)
    protos = [_unit([rng.gauss(0, 1) for _ in range(cfg.dim)])
              for _ in range(cfg.n_protos)]
    proto_values = [rng.choice((-1.0, 1.0)) for _ in range(cfg.n_protos)]
    tokens = []
    for _ in range(cfg.n_tokens):
        if rng.random() < cfg.needle_frac:
            key = _unit([rng.gauss(0, 1) for _ in range(cfg.dim)])
            tokens.append(Token(key, rng.choice((-1.0, 1.0)), True, -1))
        else:
            p = rng.randrange(cfg.n_protos)
            key = _unit([protos[p][i] + cfg.proto_noise * rng.gauss(0, 1)
                         for i in range(cfg.dim)])
            tokens.append(Token(key, proto_values[p], False, p))
    return tokens, protos, proto_values


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _phi(key):
    # The linear kernel itself: phi(k) = k.  (Positive feature maps
    # like elu+1 add a common-mode component that swamps the readout
    # unless the state is gated/decayed; the plain linear kernel is
    # the clean mechanism the paper contrasts with softmax.)
    return key


# ---------------------------------------------------------------- routers

def _novelty_scores(tokens, prefix=300, thresh=0.7, cap=64):
    """1 - max cosine to leader-cluster centers from a stream prefix."""
    centers = []
    for tok in tokens[:prefix]:
        if all(_dot(tok.key, c) < thresh for c in centers):
            centers.append(tok.key)
            if len(centers) >= cap:
                break
    if not centers:
        return [0.0] * len(tokens)
    return [1.0 - max(_dot(tok.key, c) for c in centers) for tok in tokens]


def retained_indices(cfg: ArkConfig, tokens, router: str, seed: int):
    """Indices kept in the KV cache under ``router`` at the KV budget."""
    n = len(tokens)
    if router == "full":
        return list(range(n))
    if router == "linear":
        return []
    budget = max(0, min(n, round(cfg.retain_frac * n)))
    if budget == 0:
        return []
    if router == "recency":
        return list(range(n - budget, n))
    rng = random.Random(seed * 7919 + 13)
    if router == "random":
        return sorted(rng.sample(range(n), budget))
    if router == "oracle":
        score = [1.0 if t.is_needle else 0.0 for t in tokens]
    elif router == "anti":
        score = [0.0 if t.is_needle else 1.0 for t in tokens]
    elif router == "learned":
        score = [(1.0 if t.is_needle else 0.0)
                 + cfg.router_noise * rng.gauss(0, 1) for t in tokens]
    elif router == "novelty":
        score = _novelty_scores(tokens)
    else:
        raise ValueError(f"unknown router {router!r}")
    # Ties broken toward earlier tokens: deterministic across runs.
    order = sorted(range(n), key=lambda i: (-score[i], i))
    return sorted(order[:budget])


# ---------------------------------------------------------------- readout

def evaluate(cfg: ArkConfig, router: str, seed: int) -> Metrics:
    tokens, protos, proto_values = generate_stream(cfg, seed)
    keep = retained_indices(cfg, tokens, router, seed)
    keep_set = set(keep)
    n, d = len(tokens), cfg.dim

    # Linear state over the folded tokens.
    state = [0.0] * d
    for i, tok in enumerate(tokens):
        if i in keep_set:
            continue
        phi = _phi(tok.key)
        for j in range(d):
            state[j] += phi[j] * tok.value
    has_state = len(keep) < n

    def predict(query):
        soft = None
        best_cos = -2.0
        if keep:
            num = den = 0.0
            for i in keep:
                c = _dot(query, tokens[i].key)
                if c > best_cos:
                    best_cos = c
                w = math.exp(cfg.beta * (c - 1.0))
                num += w * tokens[i].value
                den += w
            soft = num / den if den > 0 else 0.0
        lin = None
        if has_state:
            # Unnormalized linear-kernel readout, scaled so a single
            # folded token matching the query contributes ~dim/n.
            lin = d * _dot(query, state) / max(1, n - len(keep))
        if soft is None:
            return lin if lin is not None else 0.0
        if lin is None:
            return soft
        if cfg.gated:
            return soft if best_cos >= cfg.gate_cos else lin
        return cfg.gamma * soft + (1.0 - cfg.gamma) * lin

    needles = [t for t in tokens if t.is_needle]
    if len(needles) > cfg.max_queries:
        step = len(needles) / cfg.max_queries
        needles = [needles[int(i * step)] for i in range(cfg.max_queries)]
    if needles:
        preds = [(t.value, predict(t.key)) for t in needles]
        needle_acc = sum(1 for v, p in preds if v * p > 0) / len(preds)
        needle_margin = sum(v * p for v, p in preds) / len(preds)
    else:
        needle_acc = needle_margin = 0.0

    filler_hits = 0
    for p in range(cfg.n_protos):
        if proto_values[p] * predict(protos[p]) > 0:
            filler_hits += 1
    filler_acc = filler_hits / cfg.n_protos if cfg.n_protos else 0.0

    n_needles = sum(1 for t in tokens if t.is_needle)
    needle_retained = (sum(1 for i in keep if tokens[i].is_needle)
                       / n_needles) if n_needles else 0.0
    retained_frac = len(keep) / n
    state_elems = (d * d + d) if has_state else 0
    memory_frac = (2 * d * len(keep) + state_elems) / (2 * d * n)
    decode_frac = (len(keep) * d + (d * d if has_state else 0)) / (n * d)
    return Metrics(needle_acc, needle_margin, filler_acc, retained_frac,
                   needle_retained, memory_frac, decode_frac)


def run_many(cfg: ArkConfig, seeds, routers=ROUTERS):
    """Average Metrics per router over seeds (same streams per router)."""
    seeds = list(seeds)
    out = {}
    for router in routers:
        ms = [evaluate(cfg, router, s) for s in seeds]
        k = len(ms)
        out[router] = Metrics(
            needle_acc=sum(m.needle_acc for m in ms) / k,
            needle_margin=sum(m.needle_margin for m in ms) / k,
            filler_acc=sum(m.filler_acc for m in ms) / k,
            retained_frac=sum(m.retained_frac for m in ms) / k,
            needle_retained=sum(m.needle_retained for m in ms) / k,
            memory_frac=sum(m.memory_frac for m in ms) / k,
            decode_frac=sum(m.decode_frac for m in ms) / k,
        )
    return out


# ------------------------------------------------------------ closed forms

def memory_frac_formula(retain_frac: float, n_tokens: int, dim: int) -> float:
    """KV + recurrent state memory as a fraction of the full KV cache."""
    return retain_frac + (dim + 1) / (2 * n_tokens)


def implied_retain_for_memory(memory_frac: float, n_tokens: int,
                              dim: int) -> float:
    """Retained fraction implied by a published memory fraction."""
    return memory_frac - (dim + 1) / (2 * n_tokens)


def decode_frac_formula(retain_frac: float, n_tokens: int, dim: int) -> float:
    """Per-query decode ops as a fraction of full softmax attention."""
    return retain_frac + dim / n_tokens


def implied_retain_for_speedup(speedup: float, n_tokens: int,
                               dim: int) -> float:
    """Retained fraction implied by a decode speedup vs full softmax,
    if decode cost is proportional to bytes read."""
    return 1.0 / speedup - dim / n_tokens


def needle_ceiling(needle_frac: float, retain_frac: float) -> float:
    """Oracle needle-retention ceiling: at most retain/needle of the
    needles fit in the KV budget (the rest must survive the state)."""
    if needle_frac <= 0:
        return 1.0
    return min(1.0, retain_frac / needle_frac)


def linear_interference(n_folded: int, dim: int) -> float:
    """Scaling of linear-state readout noise: interference from
    n_folded unrelated folded tokens grows as sqrt(n_folded / dim)
    relative to one token's signal (random keys, unit values)."""
    return math.sqrt(n_folded / dim)


def layer_memory(need_prob: float, n_layers: int, shared: float):
    """Per-layer vs per-token routing memory (fraction of full KV).

    Each token needs the exponential kernel in a given layer with
    probability ``need_prob``.  With probability ``shared`` the need
    is one latent draw shared by all layers; otherwise layers draw
    independently.  Routing per layer/KV group retains ``need_prob``
    in every layer.  Routing per token (one decision for all layers)
    must retain the union over layers.  Returns (per_layer, union).
    """
    p = need_prob
    union_indep = 1.0 - (1.0 - p) ** n_layers
    union = shared * p + (1.0 - shared) * union_indep
    return p, union


def router_auc(router_noise: float) -> float:
    """AUC of the learned router score (needle vs filler) at noise
    sigma: P(score_needle > score_filler) for unit-mean separation."""
    if router_noise <= 0:
        return 1.0
    return 0.5 * (1.0 + math.erf(1.0 / (2.0 * router_noise)))


__all__ = [
    "ROUTERS", "ArkConfig", "Token", "Metrics", "generate_stream",
    "retained_indices", "evaluate", "run_many", "memory_frac_formula",
    "implied_retain_for_memory", "decode_frac_formula",
    "implied_retain_for_speedup", "needle_ceiling",
    "linear_interference", "layer_memory", "router_auc", "replace",
]
