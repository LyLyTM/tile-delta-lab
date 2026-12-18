"""Sealed-block trellis KV quantization with per-channel offset (SealKV-style).

SealKV (arXiv:2612.02036) quantizes the KV cache only in *sealed* blocks:
a block is coded once all its tokens have arrived.  Sealing exposes a
per-channel offset shared by neighbouring tokens that rotation alone cannot
remove; subtracting it also lifts three existing quantizers by up to 32
points on GPT-OSS-120B retrieval.  The authors report effectively lossless
quality at 3 bits and above without calibration, 6.6x KV shrink at 2 bits
losing 0.37 points on Qwen3-14B, and a shorter trellis being affordable
online at little loss.

This module isolates the mechanism on synthetic key streams: each channel
carries a slowly drifting offset shared by neighbouring tokens plus a
residual with imbalanced per-channel scale.  Quantizers compared at equal
nominal rate: uniform scalar (fixed range, no calibration), Lloyd-Max
scalar (calibrated oracle-ish reference), Hadamard rotation + scalar,
2-D trellis-coded quantization (Viterbi over token pairs, exact rate
accounting: 1 branch bit + subset index), each with no offset handling,
sealed-block mean subtraction, causal running-mean subtraction, or oracle
offset subtraction.  Pure Python, no dependencies.
"""

from __future__ import annotations

import bisect
import functools
import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class KeyStream:
    keys: tuple[tuple[float, ...], ...]      # T tokens x C channels
    offsets: tuple[tuple[float, ...], ...]   # true offset per token/channel
    scales: tuple[float, ...]                # residual std per channel


def generate_keys(
    tokens: int = 256,
    channels: int = 16,
    offset_strength: float = 2.0,
    drift: float = 0.02,
    scale_imbalance: float = 1.0,
    seed: int = 0,
) -> KeyStream:
    """Keys = drifting per-channel offset + imbalanced Gaussian residual.

    The offset starts at ``offset_strength`` (random sign per channel) and
    random-walks with step ``drift``; neighbouring tokens share almost the
    same offset, distant tokens do not.  Residual scales are lognormal
    with log-std ``scale_imbalance`` (0 = balanced).
    """
    rng = random.Random(seed)
    scales = tuple(
        math.exp(rng.gauss(0.0, scale_imbalance)) if scale_imbalance else 1.0
        for _ in range(channels)
    )
    mu = [
        offset_strength * (1.0 if rng.random() < 0.5 else -1.0)
        for _ in range(channels)
    ]
    keys, offsets = [], []
    for _ in range(tokens):
        offsets.append(tuple(mu))
        keys.append(tuple(mu[c] + rng.gauss(0.0, scales[c]) for c in range(channels)))
        mu = [m + rng.gauss(0.0, drift) for m in mu]
    return KeyStream(tuple(keys), tuple(offsets), scales)


# ---------------------------------------------------------------- quantizers

def uniform_levels(bits: int, half_range: float) -> list[float]:
    n = 2 ** bits
    step = 2.0 * half_range / n
    return [-half_range + step * (i + 0.5) for i in range(n)]


@functools.lru_cache(maxsize=None)
def lloyd_levels(bits: int, samples: int = 40000, seed: int = 7) -> list[float]:
    """Lloyd-Max levels for N(0,1): the calibrated scalar reference."""
    rng = random.Random(seed)
    xs = sorted(rng.gauss(0.0, 1.0) for _ in range(samples))
    m = 2 ** bits
    lv = [xs[(i * samples) // m] for i in range(m)]
    for _ in range(60):
        bounds = [(lv[i] + lv[i + 1]) / 2 for i in range(m - 1)]
        sums, cnt = [0.0] * m, [0] * m
        for x in xs:
            i = bisect.bisect_left(bounds, x)
            sums[i] += x
            cnt[i] += 1
        lv = [sums[i] / cnt[i] if cnt[i] else lv[i] for i in range(m)]
    return lv


def _nearest(levels: list[float], x: float) -> float:
    bounds = [(levels[i] + levels[i + 1]) / 2 for i in range(len(levels) - 1)]
    return levels[bisect.bisect_left(bounds, x)]


def scalar_quantize(values, levels: list[float]) -> list[float]:
    bounds = [(levels[i] + levels[i + 1]) / 2 for i in range(len(levels) - 1)]
    return [levels[bisect.bisect_left(bounds, v)] for v in values]


def trellis_subsets(bits: int, spacing: float, radius: float):
    """2-D expanded constellation partitioned into 4 subsets by lattice parity.

    Rate accounting is exact: per token pair the encoder spends 1 branch
    bit choosing between the two subsets the trellis allows from the
    current state, plus log2(subset size) bits inside the subset.  Subsets
    are truncated to 2**(2*bits-1) points nearest the origin, so the rate
    is exactly ``bits`` per scalar.
    """
    target = 2 ** (2 * bits - 1)
    reach = int(radius / spacing) + 1
    subsets: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for i in range(-reach, reach + 1):
        for j in range(-reach, reach + 1):
            x, y = i * spacing, j * spacing
            if x * x + y * y <= radius * radius:
                subsets.setdefault((i % 2, j % 2), []).append((x, y))
    out = []
    for key in sorted(subsets):
        pts = sorted(subsets[key], key=lambda p: p[0] ** 2 + p[1] ** 2)[:target]
        if len(pts) < target:
            raise ValueError("constellation too small for rate")
        out.append((key, pts))
    return out


# Spacing/radius tuned on N(0,1) pairs (grid search, exact rate).
TRELLIS_PARAMS = {2: (0.65, 3.1), 3: (0.40, 4.1), 4: (0.22, 4.6)}


def trellis_quantize(values, bits: int, window: int | None = None) -> list[float]:
    """Viterbi over consecutive pairs in independent blocks of ``window`` pairs.

    ``window=None`` encodes the whole sequence as one trellis (full
    traceback, needs the sealed block); a short window resets the trellis
    state every ``window`` pairs, which is what an online encoder can
    afford.  Quality loss vs full length measures SealKV's claim that a
    shorter trellis is affordable online at little loss.
    """
    spacing, radius = TRELLIS_PARAMS[bits]
    subsets = trellis_subsets(bits, spacing, radius)
    keys = [k for k, _ in subsets]
    pairs = [(values[i], values[i + 1]) for i in range(0, len(values) - 1, 2)]
    best = []
    for x, y in pairs:
        row = []
        for _, pts in subsets:
            bp = min(pts, key=lambda p: (x - p[0]) ** 2 + (y - p[1]) ** 2)
            row.append((bp, (x - bp[0]) ** 2 + (y - bp[1]) ** 2))
        best.append(row)
    block = window or len(pairs)
    committed: list[tuple[float, float]] = []
    inf = float("inf")
    for start in range(0, len(pairs), block):
        chunk = best[start:start + block]
        cost = [0.0] * 4
        back = []
        for row in chunk:
            nc, nb = [inf] * 4, [None] * 4
            for s in range(4):
                for k in range(4):
                    if keys[k][0] == keys[s][0]:
                        continue  # trellis: first parity must flip
                    c = cost[s] + row[k][1]
                    if c < nc[k]:
                        nc[k] = c
                        nb[k] = (s, row[k][0])
            cost = nc
            back.append(nb)
        state = min(range(4), key=lambda s: cost[s])
        path = []
        for tt in range(len(back) - 1, -1, -1):
            prev, pt = back[tt][state]
            path.append(pt)
            state = prev
        committed.extend(reversed(path))
    out: list[float] = []
    for x, y in committed:
        out.extend((x, y))
    if len(values) % 2:
        out.append(values[-1])
    return out


def hadamard(vec):
    """Normalized Walsh-Hadamard transform (len must be a power of two)."""
    out = list(vec)
    n = len(out)
    step = 1
    while step < n:
        for i in range(0, n, step * 2):
            for j in range(i, i + step):
                a, b = out[j], out[j + step]
                out[j], out[j + step] = a + b, a - b
        step *= 2
    scale = 1.0 / math.sqrt(n)
    return [v * scale for v in out]


# ------------------------------------------------------------------ pipeline

def offset_estimates(stream: KeyStream, mode: str, block: int):
    """Per-token offset estimate under none/sealed/causal/oracle handling."""
    keys, offsets = stream.keys, stream.offsets
    t_count, channels = len(keys), len(keys[0])
    if mode == "none":
        return [[0.0] * channels for _ in range(t_count)]
    if mode == "oracle":
        return [list(o) for o in offsets]
    if mode == "sealed":
        est = [[0.0] * channels for _ in range(t_count)]
        for start in range(0, t_count, block):
            end = min(start + block, t_count)
            for c in range(channels):
                mean = sum(keys[t][c] for t in range(start, end)) / (end - start)
                for t in range(start, end):
                    est[t][c] = mean
        return est
    if mode == "causal":
        # running mean of strictly past tokens in the current block window
        est = [[0.0] * channels for _ in range(t_count)]
        for t in range(t_count):
            start = max(0, t - block)
            if t == start:
                continue
            for c in range(channels):
                est[t][c] = sum(keys[u][c] for u in range(start, t)) / (t - start)
        return est
    raise ValueError(mode)


def reconstruct(
    stream: KeyStream,
    bits: int = 2,
    quantizer: str = "scalar",
    offset_mode: str = "sealed",
    block: int = 64,
    half_range: float = 3.0,
    window: int | None = None,
):
    """Quantize the whole stream; return reconstructed keys (T x C lists)."""
    keys = stream.keys
    t_count, channels = len(keys), len(keys[0])
    est = offset_estimates(stream, offset_mode, block)
    resid = [[keys[t][c] - est[t][c] for c in range(channels)] for t in range(t_count)]
    if quantizer == "rotation":
        # rotate each token, scalar-quantize, rotate back (own inverse)
        levels = uniform_levels(bits, half_range)
        out = []
        for t in range(t_count):
            rot = hadamard(resid[t])
            out.append(hadamard(scalar_quantize(rot, levels)))
        return [[out[t][c] + est[t][c] for c in range(channels)] for t in range(t_count)]
    recon = [[0.0] * channels for _ in range(t_count)]
    for c in range(channels):
        # per-channel scale is stored once (cheap); the offset is the question
        col_raw = [resid[t][c] for t in range(t_count)]
        scale = math.sqrt(sum(v * v for v in col_raw) / t_count) or 1.0
        col = [v / scale for v in col_raw]
        if quantizer == "scalar":
            q = scalar_quantize(col, uniform_levels(bits, half_range))
        elif quantizer == "lloyd":
            q = scalar_quantize(col, lloyd_levels(bits))
        elif quantizer == "trellis":
            q = trellis_quantize(col, bits, window=window)
        else:
            raise ValueError(quantizer)
        for t in range(t_count):
            recon[t][c] = q[t] * scale + est[t][c]
    return recon


def mse(stream: KeyStream, recon) -> float:
    total, n = 0.0, 0
    for t, row in enumerate(stream.keys):
        for c, v in enumerate(row):
            total += (v - recon[t][c]) ** 2
            n += 1
    return total / n


def retrieval_accuracy(stream: KeyStream, recon, trials: int = 200,
                       noise: float = 0.5, seed: int = 3) -> float:
    """Needle retrieval on the residual pattern.

    Query = true residual of the needle + noise; candidates are scored by
    dot product against the reconstructed residual (recon minus true
    offset).  Centering removes the shared-offset term q.mu, which is
    near-constant across neighbouring tokens and would otherwise let the
    slowly drifting offset itself act as a locality fingerprint.
    """
    rng = random.Random(seed)
    keys, offsets = stream.keys, stream.offsets
    channels = len(keys[0])
    resid_recon = [[recon[t][c] - offsets[t][c] for c in range(channels)]
                   for t in range(len(keys))]
    hits = 0
    for _ in range(trials):
        i = rng.randrange(len(keys))
        q = [keys[i][c] - offsets[i][c] + rng.gauss(0.0, noise)
             for c in range(channels)]
        best = max(range(len(keys)),
                   key=lambda t: sum(q[c] * resid_recon[t][c] for c in range(channels)))
        hits += best == i
    return hits / trials


def effective_bits(bits: int, block: int, offset_bits: int = 16) -> float:
    """Nominal bits + per-channel offset stored once per sealed block."""
    return bits + offset_bits / block


def tail_fraction(tokens: int, block: int) -> float:
    """Share of tokens still unsealed (kept at full precision) on average."""
    return (block - 1) / (2 * tokens) if tokens else 0.0
