"""Query-calibrated mixed-precision KV-cache compression, DEFECT-style
(arXiv:2612.22714).

DEFECT treats each pre-RoPE coordinate pair as the unit for codebook
learning, precision allocation and storage, weights reconstruction error by
query energy during offline calibration, and lets a global solver assign
mixed precision across heads under a target key-cache budget (2.13 bits per
element reported, 7.33x smaller than BF16).

This module isolates the rate--distortion core on synthetic pairs:

* each pair i has a key covariance Sigma_i (spread, anisotropy, orientation)
  and a query second-moment matrix W_i (energy, anisotropy, orientation);
  the attention-logit error variance contributed by quantizing the pair is
  E[(q . delta)^2] = trace(W_i E[delta delta^T]);
* analytic high-rate curves D_i(b) = A_i 2^-b with
  A_i = c sqrt(det W_i det Sigma_i) for pair vector quantization, versus
  per-dimension scalar quantization whose constant depends on the diagonal
  of both matrices (so correlation and query/key misalignment hurt it);
* allocation strategies under a total bit budget: uniform, key-only,
  query-only, full query-calibrated water-filling, greedy marginal gain and
  exact integer DP on measured curves;
* empirical Lloyd codebooks (unweighted vs query-weighted metric) trained on
  sampled keys, end-to-end attention-logit / softmax error, calibration
  shift robustness, and codebook-storage overhead amortized over context
  length (effective bits per element).

Pure Python, seeded, no dependencies.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

# High-rate VQ constant for a 2-D Gaussian (dimensionless); only ratios of
# distortions across strategies matter, so the exact value cancels.
VQ_CONST = 1.0


@dataclass(frozen=True)
class Pair:
    """One pre-RoPE coordinate pair: key covariance + query second moment."""

    key_var: tuple[float, float]  # eigenvalues of Sigma (principal axes)
    key_angle: float  # orientation of Sigma's first principal axis
    query_energy: float  # trace(W)
    query_aniso: float  # eigenvalue ratio of W (>=1)
    query_angle: float  # orientation of W's first principal axis

    def sigma(self) -> tuple[tuple[float, float], tuple[float, float]]:
        return _rotated_diag(self.key_var[0], self.key_var[1], self.key_angle)

    def weight(self) -> tuple[tuple[float, float], tuple[float, float]]:
        total = self.query_energy
        hi = total * self.query_aniso / (1.0 + self.query_aniso)
        lo = total / (1.0 + self.query_aniso)
        return _rotated_diag(hi, lo, self.query_angle)

    @property
    def det_sigma(self) -> float:
        return self.key_var[0] * self.key_var[1]

    @property
    def det_weight(self) -> float:
        w = self.weight()
        return w[0][0] * w[1][1] - w[0][1] * w[1][0]


def _rotated_diag(a: float, b: float, angle: float):
    c, s = math.cos(angle), math.sin(angle)
    return (
        (a * c * c + b * s * s, (a - b) * c * s),
        ((a - b) * c * s, a * s * s + b * c * c),
    )


def make_pairs(
    n_pairs: int,
    *,
    seed: int = 0,
    key_spread: float = 1.0,  # lognormal sigma of pair key scale
    key_aniso: float = 4.0,  # typical eigenvalue ratio inside a pair
    query_spread: float = 1.0,  # lognormal sigma of query energy
    query_aniso: float = 4.0,
    alignment: float = 0.0,  # 1 = query axis locked to key axis, -1 = crossed
) -> list[Pair]:
    """Synthetic pairs with controllable heterogeneity and alignment."""
    rng = random.Random(seed)
    pairs = []
    for _ in range(n_pairs):
        scale = math.exp(rng.gauss(0.0, key_spread))
        ratio = key_aniso * math.exp(rng.gauss(0.0, 0.3))
        var_hi = scale * math.sqrt(ratio)
        var_lo = scale / math.sqrt(ratio)
        angle = rng.uniform(0.0, math.pi)
        energy = 2.0 * math.exp(rng.gauss(0.0, query_spread))
        q_aniso = max(1.0, query_aniso * math.exp(rng.gauss(0.0, 0.3)))
        if alignment >= 0:
            offset = rng.gauss(0.0, 0.5) * (1.0 - alignment)
        else:
            offset = math.pi / 2 + rng.gauss(0.0, 0.5) * (1.0 + alignment)
        pairs.append(
            Pair(
                key_var=(var_hi, var_lo),
                key_angle=angle,
                query_energy=energy,
                query_aniso=q_aniso,
                query_angle=angle + offset,
            )
        )
    return pairs


# --------------------------------------------------------------------------
# Analytic rate--distortion curves
# --------------------------------------------------------------------------

def pair_constant(pair: Pair, *, weighted: bool = True) -> float:
    """A_i for pair VQ: D(b) = A_i 2^-b (b = bits per pair).

    Weighted (query-calibrated) VQ sees sqrt(det W det Sigma): alignment
    between query and key axes drops out entirely.  Unweighted VQ minimizes
    key MSE; its error covariance is modelled as isotropic in the whitened
    key space, E[delta delta^T] ~ kappa(b) Sigma^{1/2}-shaped, giving
    A_i ~ sqrt(det Sigma) * trace(W Sigma^{1/2}) / trace(Sigma^{1/2}),
    which does depend on alignment.
    """
    if weighted:
        return VQ_CONST * math.sqrt(pair.det_weight * pair.det_sigma)
    s_hi, s_lo = math.sqrt(pair.key_var[0]), math.sqrt(pair.key_var[1])
    # trace(W Sigma^{1/2}) with Sigma^{1/2} = R diag(s_hi, s_lo) R^T:
    # rotate W into the key frame; only its diagonal there matters.
    d = pair.query_angle - pair.key_angle
    w = pair.weight()
    # W in key frame diagonal entries:
    c, s = math.cos(pair.key_angle), math.sin(pair.key_angle)
    w00 = c * c * w[0][0] + 2 * c * s * w[0][1] + s * s * w[1][1]
    w11 = s * s * w[0][0] - 2 * c * s * w[0][1] + c * c * w[1][1]
    _ = d
    shape = (w00 * s_hi + w11 * s_lo) / (s_hi + s_lo)
    return VQ_CONST * math.sqrt(pair.det_sigma) * shape


def scalar_constant(pair: Pair) -> float:
    """A_i for per-dimension scalar quantization with optimal bit split
    between the two coordinates: D(b) = A_i 2^-b where the constant uses
    only the diagonals, A = c sqrt(W00 Sigma00 W11 Sigma11)... with the
    usual scalar high-rate factor folded into VQ_CONST for comparability
    of shape (the scalar/VQ gap itself is measured empirically)."""
    sigma = pair.sigma()
    w = pair.weight()
    return VQ_CONST * math.sqrt(w[0][0] * sigma[0][0] * w[1][1] * sigma[1][1])


def distortion(constants: list[float], bits: list[float]) -> float:
    return sum(a * 2.0 ** (-b) for a, b in zip(constants, bits))


# --------------------------------------------------------------------------
# Allocation strategies (bits per pair, total budget B)
# --------------------------------------------------------------------------

def alloc_uniform(n: int, budget: float) -> list[float]:
    return [budget / n] * n


def alloc_waterfill(constants: list[float], budget: float) -> list[float]:
    """Continuous optimum for D = sum A_i 2^-b_i: b_i = B/n + log2(A_i/G)
    with G the geometric mean, clipped at 0 with redistribution."""
    n = len(constants)
    active = list(range(n))
    bits = [0.0] * n
    remaining = budget
    while active:
        geo = math.exp(sum(math.log(constants[i]) for i in active) / len(active))
        trial = {i: remaining / len(active) + math.log2(constants[i] / geo) for i in active}
        negative = [i for i in active if trial[i] < 0.0]
        if not negative:
            for i in active:
                bits[i] = trial[i]
            break
        for i in negative:
            bits[i] = 0.0
            active.remove(i)
    return bits


def alloc_greedy(curves: list[list[float]], budget: int) -> list[int]:
    """Greedy marginal-gain integer allocation on measured distortion
    curves curves[i][b] for b = 0..len-1."""
    n = len(curves)
    bits = [0] * n
    for _ in range(budget):
        best_i, best_gain = -1, -1.0
        for i in range(n):
            b = bits[i]
            if b + 1 < len(curves[i]):
                gain = curves[i][b] - curves[i][b + 1]
                if gain > best_gain:
                    best_i, best_gain = i, gain
        if best_i < 0:
            break
        bits[best_i] += 1
    return bits


def alloc_dp(curves: list[list[float]], budget: int) -> list[int]:
    """Exact integer allocation by dynamic programming (the global solver)."""
    n = len(curves)
    inf = float("inf")
    # dp[i][used] = min distortion using first i pairs
    dp = [[inf] * (budget + 1) for _ in range(n + 1)]
    choice = [[0] * (budget + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(n):
        max_b = min(len(curves[i]) - 1, budget)
        for used in range(budget + 1):
            if dp[i][used] == inf:
                continue
            for b in range(max_b + 1):
                if used + b > budget:
                    break
                val = dp[i][used] + curves[i][b]
                if val < dp[i + 1][used + b]:
                    dp[i + 1][used + b] = val
                    choice[i + 1][used + b] = b
    used = min(range(budget + 1), key=lambda u: dp[n][u])
    bits = [0] * n
    for i in range(n, 0, -1):
        b = choice[i][used]
        bits[i - 1] = b
        used -= b
    return bits


def strategy_bits(
    pairs: list[Pair], budget: float, strategy: str
) -> list[float]:
    """Continuous allocations from partial information.

    uniform: same bits everywhere.  key: water-fill on key scale only
    (sqrt(det Sigma)).  query: water-fill on query energy only.
    full: water-fill on the true query-calibrated constant.
    """
    n = len(pairs)
    if strategy == "uniform":
        return alloc_uniform(n, budget)
    if strategy == "key":
        consts = [math.sqrt(p.det_sigma) for p in pairs]
    elif strategy == "query":
        consts = [math.sqrt(p.det_weight) for p in pairs]
    elif strategy == "full":
        consts = [pair_constant(p) for p in pairs]
    else:
        raise ValueError(strategy)
    return alloc_waterfill(consts, budget)


# --------------------------------------------------------------------------
# Empirical codebooks (Lloyd) and end-to-end attention error
# --------------------------------------------------------------------------

def sample_keys(pair: Pair, n: int, rng: random.Random) -> list[tuple[float, float]]:
    c, s = math.cos(pair.key_angle), math.sin(pair.key_angle)
    sd_hi, sd_lo = math.sqrt(pair.key_var[0]), math.sqrt(pair.key_var[1])
    out = []
    for _ in range(n):
        x, y = rng.gauss(0.0, sd_hi), rng.gauss(0.0, sd_lo)
        out.append((c * x - s * y, s * x + c * y))
    return out


def sample_queries(pair: Pair, n: int, rng: random.Random) -> list[tuple[float, float]]:
    w = pair.weight()
    # Cholesky of W
    l00 = math.sqrt(w[0][0])
    l10 = w[1][0] / l00
    l11 = math.sqrt(max(w[1][1] - l10 * l10, 0.0))
    return [
        (l00 * rng.gauss(0.0, 1.0), l10 * rng.gauss(0.0, 1.0) + l11 * rng.gauss(0.0, 1.0))
        for _ in range(n)
    ]


def train_codebook(
    points: list[tuple[float, float]],
    bits: int,
    *,
    weight: tuple[tuple[float, float], tuple[float, float]] | None = None,
    seed: int = 0,
    iters: int = 25,
) -> list[tuple[float, float]]:
    """Lloyd's algorithm; with `weight`, assignment and centroid updates use
    the query metric d(x,c) = (x-c)^T W (x-c) (centroid = plain mean still,
    since W is constant per pair)."""
    k = 1 << bits
    if k == 1:
        mx = sum(p[0] for p in points) / len(points)
        my = sum(p[1] for p in points) / len(points)
        return [(mx, my)]
    rng = random.Random(seed)
    centroids = [points[i] for i in rng.sample(range(len(points)), k)]
    w00, w01, w11 = (1.0, 0.0, 1.0) if weight is None else (weight[0][0], weight[0][1], weight[1][1])
    for _ in range(iters):
        sums = [[0.0, 0.0, 0] for _ in range(k)]
        for x, y in points:
            best, best_d = 0, float("inf")
            for j, (cx, cy) in enumerate(centroids):
                dx, dy = x - cx, y - cy
                d = w00 * dx * dx + 2.0 * w01 * dx * dy + w11 * dy * dy
                if d < best_d:
                    best, best_d = j, d
            sums[best][0] += x
            sums[best][1] += y
            sums[best][2] += 1
        new = []
        for j, (sx, sy, cnt) in enumerate(sums):
            if cnt:
                new.append((sx / cnt, sy / cnt))
            else:  # reseed empty cell at a random point
                new.append(points[rng.randrange(len(points))])
        if new == centroids:
            break
        centroids = new
    return centroids


def quantize(
    points: list[tuple[float, float]],
    codebook: list[tuple[float, float]],
    *,
    weight=None,
) -> list[tuple[float, float]]:
    w00, w01, w11 = (1.0, 0.0, 1.0) if weight is None else (weight[0][0], weight[0][1], weight[1][1])
    out = []
    for x, y in points:
        best, best_d = codebook[0], float("inf")
        for cx, cy in codebook:
            dx, dy = x - cx, y - cy
            d = w00 * dx * dx + 2.0 * w01 * dx * dy + w11 * dy * dy
            if d < best_d:
                best, best_d = (cx, cy), d
        out.append(best)
    return out


def weighted_error(
    keys: list[tuple[float, float]],
    recon: list[tuple[float, float]],
    weight,
) -> float:
    """Mean (delta^T W delta) = expected squared logit error from this pair."""
    w00, w01, w11 = weight[0][0], weight[0][1], weight[1][1]
    total = 0.0
    for (x, y), (rx, ry) in zip(keys, recon):
        dx, dy = x - rx, y - ry
        total += w00 * dx * dx + 2.0 * w01 * dx * dy + w11 * dy * dy
    return total / len(keys)


def attention_error(
    pairs: list[Pair],
    bits: list[int],
    *,
    n_tokens: int = 256,
    n_queries: int = 64,
    seed: int = 0,
    weighted_codebooks: bool = True,
    calib_keys: int = 800,
) -> dict[str, float]:
    """End-to-end: train per-pair codebooks, quantize a token set, measure
    logit RMSE, softmax KL and top-1 flip rate against exact attention."""
    rng = random.Random(seed)
    exact_keys: list[list[tuple[float, float]]] = []  # [token][pair]
    recon_keys: list[list[tuple[float, float]]] = []
    per_pair_keys = []
    per_pair_recon = []
    for pair, b in zip(pairs, bits):
        calib = sample_keys(pair, calib_keys, rng)
        w = pair.weight() if weighted_codebooks else None
        codebook = train_codebook(calib, b, weight=w, seed=rng.randrange(1 << 30))
        keys = sample_keys(pair, n_tokens, rng)
        recon = quantize(keys, codebook, weight=w)
        per_pair_keys.append(keys)
        per_pair_recon.append(recon)
    for t in range(n_tokens):
        exact_keys.append([per_pair_keys[i][t] for i in range(len(pairs))])
        recon_keys.append([per_pair_recon[i][t] for i in range(len(pairs))])
    queries = [
        [sample_queries(pair, 1, rng)[0] for pair in pairs] for _ in range(n_queries)
    ]
    scale = 1.0 / math.sqrt(2 * len(pairs))
    logit_se, kl_total, flips = 0.0, 0.0, 0
    for query in queries:
        exact_logits, recon_logits = [], []
        for t in range(n_tokens):
            e = sum(q[0] * k[0] + q[1] * k[1] for q, k in zip(query, exact_keys[t]))
            r = sum(q[0] * k[0] + q[1] * k[1] for q, k in zip(query, recon_keys[t]))
            exact_logits.append(e * scale)
            recon_logits.append(r * scale)
        logit_se += sum((e - r) ** 2 for e, r in zip(exact_logits, recon_logits)) / n_tokens
        pe = _softmax(exact_logits)
        pr = _softmax(recon_logits)
        kl_total += sum(p * math.log(p / max(q, 1e-300)) for p, q in zip(pe, pr) if p > 0)
        if max(range(n_tokens), key=lambda i: exact_logits[i]) != max(
            range(n_tokens), key=lambda i: recon_logits[i]
        ):
            flips += 1
    return {
        "logit_rmse": math.sqrt(logit_se / n_queries),
        "softmax_kl": kl_total / n_queries,
        "top1_flip": flips / n_queries,
    }


def _softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    total = sum(exps)
    return [e / total for e in exps]


# --------------------------------------------------------------------------
# Storage accounting
# --------------------------------------------------------------------------

def effective_bpe(
    bits_per_pair: list[int],
    *,
    context: int,
    codebook_bits_per_coord: int = 16,
    heads: int = 1,
) -> float:
    """Bits per element including per-pair codebooks amortized over the
    context.  Codebooks are per head per pair: sum_i 2^{b_i} centroids x
    2 coords; labels cost sum_i b_i bits per token per head."""
    n_pairs = len(bits_per_pair)
    label_bits = sum(bits_per_pair)  # per token per head
    codebook_bits = sum((1 << b) * 2 * codebook_bits_per_coord for b in bits_per_pair)
    total = heads * (label_bits * context + codebook_bits)
    elements = heads * context * 2 * n_pairs
    return total / elements


def implied_overhead_bpe(reported_bpe: float, storage_reduction: float, bf16_bits: float = 16.0) -> float:
    """Invert a reported (BPE, reduction vs BF16) pair: the reduction
    implies an effective BPE of bf16/reduction; the gap over the label BPE
    is overhead (codebooks, scales, alignment)."""
    return bf16_bits / storage_reduction - reported_bpe
