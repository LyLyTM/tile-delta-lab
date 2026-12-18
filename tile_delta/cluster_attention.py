"""Second-order cluster estimation for sparse attention.

Simulation of the mechanism in RetroInferV2 (arXiv:2612.25912,
16/12/2026): cluster-based sparse attention retrieves important KVs
exactly and estimates the remaining clusters from their centroids
(first order).  RetroInferV2 adds a second-order Taylor correction
using the diagonal cluster variance, fetching no additional tokens;
the authors report the accuracy gap to full attention narrowing by
over 30% on RULER and 80% on LongBench, attention latency cut by up
to 81.7% (fused kernel) and up to 67% higher peak throughput than
the original RetroInfer.

The quantity a cluster contributes to attention is
S = sum_i exp(q . k_i).  Writing k_i = mu + delta_i, the first-order
estimate n * exp(q . mu) always underestimates (Jensen), by a factor
that depends only on the distribution of the scalar projections
q . delta_i.  The diagonal second-order estimate multiplies by
exp(0.5 * sum_j q_j^2 Var_j), which is exact in expectation when the
projections are Gaussian with independent coordinates -- and wrong
in instructive ways when coordinates correlate along q, when the
cluster is multimodal or skewed, or when values correlate with the
key deviation.  Pure Python, no dependencies.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


# ---------------------------------------------------------------- cluster

@dataclass
class Cluster:
    keys: list[list[float]]
    values: list[float]          # scalar value per token (one head, one dim)

    @property
    def n(self) -> int:
        return len(self.keys)

    @property
    def dim(self) -> int:
        return len(self.keys[0])

    def centroid(self) -> list[float]:
        d, n = self.dim, self.n
        return [sum(k[j] for k in self.keys) / n for j in range(d)]

    def diag_variance(self, mu: list[float] | None = None) -> list[float]:
        mu = mu or self.centroid()
        d, n = self.dim, self.n
        return [sum((k[j] - mu[j]) ** 2 for k in self.keys) / n
                for j in range(d)]

    def covariance(self, mu: list[float] | None = None) -> list[list[float]]:
        mu = mu or self.centroid()
        d, n = self.dim, self.n
        return [[sum((k[a] - mu[a]) * (k[b] - mu[b]) for k in self.keys) / n
                 for b in range(d)] for a in range(d)]

    def mean_value(self) -> float:
        return sum(self.values) / self.n


def make_cluster(rng: random.Random, n: int, dim: int, sigma: float,
                 shape: str = "gaussian", rho: float = 0.0,
                 value_corr: float = 0.0,
                 centre: list[float] | None = None) -> Cluster:
    """Synthetic cluster with controlled spread, shape and correlation.

    ``shape``: gaussian | two_point | uniform | skewed (all matched to
    per-coordinate variance sigma^2 in expectation).  ``rho`` mixes a
    shared factor into every coordinate (equicorrelation).  Values are
    ``value_corr * (mean key deviation / sigma) + noise`` so value-key
    correlation is dialled directly.
    """
    centre = centre or [0.0] * dim
    keys, values = [], []
    for _ in range(n):
        shared = rng.gauss(0.0, 1.0)
        dev = []
        for j in range(dim):
            z = math.sqrt(rho) * shared + math.sqrt(1.0 - rho) * _draw(rng, shape)
            dev.append(sigma * z)
        keys.append([centre[j] + dev[j] for j in range(dim)])
        signal = sum(dev) / (dim * sigma) if sigma > 0 else 0.0
        values.append(value_corr * signal + rng.gauss(0.0, 1.0))
    return Cluster(keys, values)


def _draw(rng: random.Random, shape: str) -> float:
    if shape == "gaussian":
        return rng.gauss(0.0, 1.0)
    if shape == "two_point":
        return 1.0 if rng.random() < 0.5 else -1.0
    if shape == "uniform":
        return rng.uniform(-math.sqrt(3.0), math.sqrt(3.0))
    if shape == "skewed":
        # centred exponential: variance 1, third cumulant 2
        return rng.expovariate(1.0) - 1.0
    raise ValueError(f"unknown shape {shape!r}")


def make_query(rng: random.Random, dim: int, norm: float = 1.0,
               direction: list[float] | None = None) -> list[float]:
    if direction is not None:
        base = math.sqrt(sum(x * x for x in direction))
        return [norm * x / base for x in direction]
    q = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    base = math.sqrt(sum(x * x for x in q))
    return [norm * x / base for x in q]


# ---------------------------------------------------------------- estimates

def exact_score(cluster: Cluster, q: list[float]) -> float:
    return sum(math.exp(sum(q[j] * k[j] for j in range(cluster.dim)))
               for k in cluster.keys)


def exact_weighted(cluster: Cluster, q: list[float]) -> float:
    """Numerator sum_i exp(q.k_i) v_i (scalar values)."""
    return sum(math.exp(sum(q[j] * k[j] for j in range(cluster.dim))) * v
               for k, v in zip(cluster.keys, cluster.values))


def estimate_first(cluster: Cluster, q: list[float]) -> float:
    mu = cluster.centroid()
    return cluster.n * math.exp(sum(q[j] * mu[j] for j in range(cluster.dim)))


def estimate_second_diag(cluster: Cluster, q: list[float]) -> float:
    mu = cluster.centroid()
    var = cluster.diag_variance(mu)
    expo = sum(q[j] * mu[j] for j in range(cluster.dim)) \
        + 0.5 * sum(q[j] ** 2 * var[j] for j in range(cluster.dim))
    return cluster.n * math.exp(expo)


def estimate_second_full(cluster: Cluster, q: list[float]) -> float:
    mu = cluster.centroid()
    cov = cluster.covariance(mu)
    d = cluster.dim
    quad = sum(q[a] * cov[a][b] * q[b] for a in range(d) for b in range(d))
    expo = sum(q[j] * mu[j] for j in range(d)) + 0.5 * quad
    return cluster.n * math.exp(expo)


def estimate_weighted(cluster: Cluster, q: list[float],
                      value_aware: bool = False) -> float:
    """Numerator estimate: score estimate times mean value, optionally
    plus the first-order value-key covariance term
    n * exp(q.mu + 0.5 q' Sigma q) * Cov(v, q.delta)."""
    base = estimate_second_diag(cluster, q)
    if not value_aware:
        return base * cluster.mean_value()
    mu = cluster.centroid()
    d, n = cluster.dim, cluster.n
    vbar = cluster.mean_value()
    cov_v = sum((v - vbar) * sum(q[j] * (k[j] - mu[j]) for j in range(d))
                for k, v in zip(cluster.keys, cluster.values)) / n
    return base * (vbar + cov_v)


def log_ratio(estimate: float, exact: float) -> float:
    return math.log(estimate / exact)


# ---------------------------------------------------------------- retrieval

@dataclass
class RetrievalResult:
    fetched_fraction: float
    output_error: float        # |estimated attention output - exact|
    score_log_error: float     # log(estimated total score / exact)


def attention_output(clusters: list[Cluster], q: list[float],
                     fetch: set[int] | None = None,
                     order: str = "second") -> tuple[float, float]:
    """(output, total score); clusters in ``fetch`` are exact, the rest
    estimated (``order`` first|second).  fetch=None means all exact."""
    num = den = 0.0
    for i, c in enumerate(clusters):
        if fetch is None or i in fetch:
            den += exact_score(c, q)
            num += exact_weighted(c, q)
        elif order == "first":
            den += estimate_first(c, q)
            num += estimate_first(c, q) * c.mean_value()
        else:
            den += estimate_second_diag(c, q)
            num += estimate_weighted(c, q)
    return num / den, den


def rank_clusters(clusters: list[Cluster], q: list[float],
                  order: str) -> list[int]:
    """Cluster indices by estimated score, descending."""
    est = estimate_first if order == "first" else estimate_second_diag
    return sorted(range(len(clusters)),
                  key=lambda i: est(clusters[i], q), reverse=True)


def retrieval_sweep(clusters: list[Cluster], q: list[float],
                    fractions: list[float], order: str) -> list[RetrievalResult]:
    exact_out, exact_den = attention_output(clusters, q)
    ranking = rank_clusters(clusters, q, order)
    total = sum(c.n for c in clusters)
    rows = []
    for frac in fractions:
        k = int(round(frac * len(clusters)))
        fetch = set(ranking[:k])
        out, den = attention_output(clusters, q, fetch, order)
        rows.append(RetrievalResult(
            fetched_fraction=sum(clusters[i].n for i in fetch) / total,
            output_error=abs(out - exact_out),
            score_log_error=math.log(den / exact_den)))
    return rows


# ---------------------------------------------------------------- cost model

def bytes_fetched(n_tokens: int, dim: int, n_clusters: int,
                  fetched_fraction: float, order: str = "second",
                  bytes_per_float: int = 2) -> int:
    """KV bytes read: fetched tokens exact (key+value), remaining
    clusters pay centroid (+ diagonal variance at second order)."""
    exact = fetched_fraction * n_tokens * (dim + dim)
    summary_dim = dim if order == "first" else 2 * dim
    summary = (1.0 - fetched_fraction) * n_clusters * summary_dim
    return int((exact + summary) * bytes_per_float)


def implied_fixed_share(speedup: float, fetched_fraction: float) -> float:
    """Invert Amdahl: speedup = 1 / (fixed + (1-fixed)*fetched)."""
    return (1.0 / speedup - fetched_fraction) / (1.0 - fetched_fraction)


def aggregate(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return mean, math.sqrt(var)
