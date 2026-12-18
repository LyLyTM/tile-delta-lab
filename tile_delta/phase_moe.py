"""Bounding the expert explosion in block diffusion MoE serving.

Simulation of the mechanism behind Phase-MoE (arXiv:2612.27657): in a block
diffusion language model each token routes to a few experts, but the tokens
of a block -- and worse, of a whole continuous-batching step whose requests
sit at different denoising phases (masked-token counts) -- collectively
activate nearly the whole expert pool.  Every distinct expert's weights must
stream from HBM into SRAM, so decode becomes memory-bound even though each
token is sparse.  Phase-MoE coordinates routing and scheduling by phase:
during training the router is restricted to a per-phase expert pool
(Top-128 / Top-96 of the pool), and at inference requests at nearby phases
are batched together so they reuse the same loaded weights.  The authors
report 44.9% fewer distinct expert activations at Top-128 (56.2% at
Top-96), 31.8% lower MoE kernel latency and 7.3% higher throughput over
unconstrained FCFS serving.

This module isolates the combinatorics with a synthetic router.  Each expert
has a preferred denoising phase and a popularity; a token's router score is

    score(e) = popularity[e] - ((phase - mu[e]) / width)^2
               + content_bias[request][e] + token noise,

and the token takes its top-k experts.  On top of that we measure:

- the explosion curve itself: distinct experts per batch vs tokens, against
  the closed form for uniform independent routing,
  ``E * (1 - ((E-k)/E)**N)``;
- how much phase correlation alone (narrow affinity width, low noise) bounds
  a single block, and how content/token noise re-opens it;
- the three serving strategies: FCFS batches, phase-grouped batches, and a
  per-phase pool restriction (with or without grouping), priced in distinct
  experts and in router-score regret against unrestricted routing -- the
  quality proxy a trained restriction would have to buy back;
- pool overlap between adjacent phases (why grouping nearby phases reuses
  weights) and how a popularity skew already bounds the explosion before any
  phase machinery;
- a queueing scheduler that trades waiting time for phase coherence;
- a latency model ``fixed + distinct * load + tokens * k * compute`` and the
  inversion of the paper's numbers: a 44.9% distinct cut buying 31.8%
  kernel latency implies weight loading was ~71% of that kernel.

Everything is pure Python and deterministic per seed.  Numbers measure the
routing/scheduling mechanism, not the quality of any real model; the regret
proxy is what training under the restriction would need to erase.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


# ------------------------------------------------------------------- router


@dataclass
class RouterConfig:
    experts: int = 256
    phases: int = 16
    top_k: int = 8
    width: float = 3.0        # phase-affinity width, in phase units
    popularity_sd: float = 0.5
    content_sd: float = 0.7   # per-request score bias sd
    token_sd: float = 1.0     # per-token score noise sd


@dataclass
class Router:
    cfg: RouterConfig
    mu: list[float]           # preferred phase per expert
    popularity: list[float]
    affinity: list[list[float]]  # affinity[phase][expert], noiseless score

    def pool(self, phase: int, size: int) -> list[int]:
        """Top-``size`` experts by noiseless affinity at ``phase``."""
        order = sorted(range(self.cfg.experts),
                       key=lambda e: -self.affinity[phase][e])
        return sorted(order[:size])


def make_router(cfg: RouterConfig, rng: random.Random) -> Router:
    mu = [rng.uniform(0.0, cfg.phases - 1) for _ in range(cfg.experts)]
    popularity = [rng.gauss(0.0, cfg.popularity_sd) for _ in range(cfg.experts)]
    affinity = [
        [popularity[e] - ((p - mu[e]) / cfg.width) ** 2
         for e in range(cfg.experts)]
        for p in range(cfg.phases)
    ]
    return Router(cfg=cfg, mu=mu, popularity=popularity, affinity=affinity)


@dataclass
class Request:
    phase: int
    tokens: int
    content: list[float]  # per-expert content bias, shared by its tokens


def make_request(router: Router, phase: int, tokens: int,
                 rng: random.Random) -> Request:
    content = [rng.gauss(0.0, router.cfg.content_sd)
               for _ in range(router.cfg.experts)]
    return Request(phase=phase, tokens=tokens, content=content)


def route_token(router: Router, request: Request, rng: random.Random,
                pool: list[int] | None = None) -> tuple[list[int], float]:
    """Top-k experts for one token; returns (experts, mean chosen score).

    The score is the *unrestricted* router score of the chosen experts, so a
    pool-restricted choice can be priced against free routing.
    """
    cfg = router.cfg
    base = router.affinity[request.phase]
    candidates = pool if pool is not None else range(cfg.experts)
    scored = [(base[e] + request.content[e] + rng.gauss(0.0, cfg.token_sd), e)
              for e in candidates]
    scored.sort(reverse=True)
    chosen = scored[: cfg.top_k]
    return [e for _, e in chosen], sum(s for s, _ in chosen) / cfg.top_k


def route_request(router: Router, request: Request, rng: random.Random,
                  pool: list[int] | None = None) -> tuple[set[int], float]:
    """Distinct experts over the request's tokens + mean chosen score."""
    distinct: set[int] = set()
    score_sum = 0.0
    for _ in range(request.tokens):
        experts, score = route_token(router, request, rng, pool)
        distinct.update(experts)
        score_sum += score
    return distinct, score_sum / request.tokens


# --------------------------------------------------------------- strategies


@dataclass
class BatchMetrics:
    distinct: float        # mean distinct experts per batch
    distinct_frac: float   # distinct / experts
    regret: float          # mean score lost vs unrestricted routing (per token)
    batches: int


def _batch_distinct(router: Router, batch: list[Request],
                    rng: random.Random, pool_size: int | None,
                    free_scores: dict[int, float]) -> tuple[int, float]:
    distinct: set[int] = set()
    regret_sum = 0.0
    tokens = 0
    pools: dict[int, list[int]] = {}
    for req in batch:
        pool = None
        if pool_size is not None:
            if req.phase not in pools:
                pools[req.phase] = router.pool(req.phase, pool_size)
            pool = pools[req.phase]
        got, score = route_request(router, req, rng, pool)
        distinct |= got
        regret_sum += (free_scores[id(req)] - score) * req.tokens
        tokens += req.tokens
    return len(distinct), regret_sum / max(tokens, 1)


def evaluate_serving(router: Router, requests: list[Request], batch_size: int,
                     strategy: str, rng: random.Random,
                     pool_size: int | None = None) -> BatchMetrics:
    """Batch ``requests`` under a strategy and measure distinct experts.

    Strategies: ``fcfs`` (arrival order), ``phase`` (sort by phase, chunk).
    ``pool_size`` additionally restricts each request's router to its phase
    pool.  Regret is measured against the same requests routed unrestricted
    with an independent noise draw, so it is an expectation, not a pairing.
    """
    if strategy not in ("fcfs", "phase"):
        raise ValueError(f"unknown strategy {strategy!r}")
    free_scores = {}
    for req in requests:
        _, score = route_request(router, req, rng, None)
        free_scores[id(req)] = score
    ordered = list(requests)
    if strategy == "phase":
        ordered.sort(key=lambda r: r.phase)
    distincts, regrets = [], []
    for i in range(0, len(ordered), batch_size):
        d, regret = _batch_distinct(router, ordered[i:i + batch_size], rng,
                                    pool_size, free_scores)
        distincts.append(d)
        regrets.append(regret)
    mean_d = sum(distincts) / len(distincts)
    return BatchMetrics(distinct=mean_d,
                        distinct_frac=mean_d / router.cfg.experts,
                        regret=sum(regrets) / len(regrets),
                        batches=len(distincts))


def expected_distinct_uniform(experts: int, top_k: int, tokens: int) -> float:
    """Closed form: each token picks k of E experts uniformly, independently."""
    return experts * (1.0 - ((experts - top_k) / experts) ** tokens)


def pool_overlap(router: Router, size: int, phase_gap: int = 1) -> float:
    """Mean |pool(p) ∩ pool(p+gap)| / size over adjacent phase pairs."""
    pools = [set(router.pool(p, size)) for p in range(router.cfg.phases)]
    vals = [len(pools[p] & pools[p + phase_gap]) / size
            for p in range(router.cfg.phases - phase_gap)]
    return sum(vals) / len(vals)


# ---------------------------------------------------------------- scheduler


@dataclass
class ScheduleMetrics:
    distinct: float
    mean_wait: float   # steps between arrival and batch start
    max_wait: int
    batches: int


def simulate_scheduler(router: Router, arrivals: list[list[Request]],
                       batch_size: int, window: int,
                       rng: random.Random) -> ScheduleMetrics:
    """Continuous batching over discrete steps.

    Each step, new requests arrive and at most one batch launches (the
    service rate), provided the queue holds at least ``batch_size``
    requests -- or arrivals are exhausted and the queue is non-empty.  ``window`` is how far into the queue the
    scheduler may look: it seeds the batch with the oldest request and fills
    it with the nearest-phase requests among the first ``window`` queued
    (``window == batch_size`` is pure FCFS).  Larger windows buy phase
    coherence with waiting time for the requests skipped over.
    """
    queue: list[tuple[int, Request]] = []
    distincts: list[int] = []
    waits: list[int] = []
    step = 0
    total = sum(len(a) for a in arrivals)
    launched = 0
    while launched < total:
        if step < len(arrivals):
            queue.extend((step, r) for r in arrivals[step])
        if queue and (len(queue) >= batch_size or step >= len(arrivals)):
            seed_step, seed = queue[0]
            look = queue[: max(window, batch_size)]
            rest = sorted(look[1:], key=lambda t: abs(t[1].phase - seed.phase))
            picked = [queue[0]] + rest[: batch_size - 1]
            picked_ids = {id(r) for _, r in picked}
            queue = [t for t in queue if id(t[1]) not in picked_ids]
            distinct: set[int] = set()
            for _, req in picked:
                got, _ = route_request(router, req, rng, None)
                distinct |= got
            distincts.append(len(distinct))
            waits.extend(step - s for s, _ in picked)
            launched += len(picked)
        step += 1
    return ScheduleMetrics(distinct=sum(distincts) / len(distincts),
                           mean_wait=sum(waits) / len(waits),
                           max_wait=max(waits),
                           batches=len(distincts))


# ------------------------------------------------------------------ latency


def kernel_latency(distinct: float, tokens: int, top_k: int,
                   load_cost: float, compute_cost: float = 1.0,
                   fixed: float = 0.0) -> float:
    """fixed + distinct*load + tokens*k*compute, in arbitrary units."""
    return fixed + distinct * load_cost + tokens * top_k * compute_cost


def implied_load_share(distinct_cut: float, latency_cut: float) -> float:
    """If latency = load_share*distinct + rest, the share that makes a
    ``distinct_cut`` fraction reduction produce a ``latency_cut`` reduction."""
    if distinct_cut <= 0:
        raise ValueError("distinct_cut must be positive")
    return latency_cut / distinct_cut
