"""Attention-to-MLP interaction vs depth scaling (Beyond Stability-style).

Beyond Stability (arXiv:2612.26055) writes a Transformer block as

    X' = X + a_L * A(X) + b_L * M(H),   H = X + c_L * A(X)

where ``a_L``/``b_L`` are residual multipliers (Depth-muP: ``L^-1/2``,
CompleteP: ``L^-1``) and ``c_L`` is how much of the attention output
enters the MLP input.  The standard sequential block ties ``c_L = a_L``.
The paper shows the accumulated interaction
``b_L * sum_l [M(X_l + c_L A(X_l)) - M(X_l)]`` then decays with depth
(Depth-muP ``O(L^-1/2)``; CompleteP ``O(L^-3/2)`` at initialization,
``O(L^-1)`` after one gradient update), while an independent
``c_L = Theta(1)`` removes the tied decay factor.  Gains are sensitive
to ``c_L``, so the authors also try input-dependent gates; signed SiLU
and linear gates beat a positive-only sigmoid gate.

This module isolates that mechanism on synthetic single-token blocks:
random attention maps ``A(x) = tanh(W_v x / sqrt(d))`` and random
two-layer ReLU MLPs, propagated exactly through the decomposition
above.  Nothing is trained.  Measured: per-block and accumulated
interaction RMS, residual-stream RMS (stability), MLP-input RMS,
coherence of the interaction sum (``||sum I||`` vs the incoherent
``sqrt(L)`` prediction), log-log depth slopes, sensitivity of a
signal-plus-noise task to the coefficient ``c``, and how well gate
families (sigmoid / linear / signed SiLU) can represent a signed
optimal coefficient.

Pure Python, no dependencies.  This is a mechanism model at
initialization with incoherent random blocks, not a trained
Transformer: no normalization, no sequence, no learning.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

SCHEMES = ("depth_mup", "completep")
MODES = ("tied", "independent", "parallel")
GATES = ("sigmoid", "linear", "signed_silu", "fixed")


def residual_scale(scheme: str, depth: int) -> float:
    """Residual multiplier a_L = b_L for a depth-scaling scheme."""
    if depth < 1:
        raise ValueError("depth must be >= 1")
    if scheme == "depth_mup":
        return depth ** -0.5
    if scheme == "completep":
        return depth ** -1.0
    raise ValueError(f"unknown scheme {scheme!r}")


def interaction_coeff(scheme: str, depth: int, mode: str,
                      c: float = 1.0) -> float:
    """Attention-to-MLP coefficient c_L under tied/independent/parallel."""
    if mode == "tied":
        return residual_scale(scheme, depth)
    if mode == "independent":
        return c
    if mode == "parallel":
        return 0.0
    raise ValueError(f"unknown mode {mode!r}")


def predicted_slope(scheme: str, mode: str) -> float:
    """Incoherent-sum log-log slope of accumulated interaction vs L.

    Accumulated RMS ~ b_L * sqrt(L) * c_L (random blocks, interaction
    vectors roughly independent), so the exponent is
    log_L(b_L * sqrt(L) * c_L).
    """
    b_exp = -0.5 if scheme == "depth_mup" else -1.0
    if mode == "tied":
        c_exp = b_exp
    elif mode == "independent":
        c_exp = 0.0
    elif mode == "parallel":
        return float("-inf")
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return b_exp + 0.5 + c_exp


@dataclass(frozen=True)
class Block:
    w_v: tuple  # dim x dim attention value map
    w_1: tuple  # hidden x dim MLP up projection
    w_2: tuple  # dim x hidden MLP down projection


@dataclass(frozen=True)
class DepthMetrics:
    depth: int
    scheme: str
    mode: str
    coeff: float
    accumulated_rms: float    # RMS/coordinate of b_L * sum_l I_l
    per_block_rms: float      # mean RMS/coordinate of I_l (before b_L)
    coherence: float          # ||sum I|| / (sqrt(L) * mean ||I||)
    final_rms: float          # residual stream RMS at the end
    max_stream_rms: float     # worst residual RMS along depth
    mean_input_rms: float     # mean MLP-input H RMS
    attention_term_rms: float  # RMS of a_L * sum A(X_l)
    mlp_term_rms: float        # RMS of b_L * sum M(X_l)


def _matrix(rng: random.Random, rows: int, cols: int) -> tuple:
    return tuple(tuple(rng.gauss(0.0, 1.0) for _ in range(cols))
                 for _ in range(rows))


def make_blocks(depth: int, seed: int, dim: int = 16,
                hidden: int = 24) -> list:
    rng = random.Random(seed)
    return [Block(_matrix(rng, dim, dim), _matrix(rng, hidden, dim),
                  _matrix(rng, dim, hidden)) for _ in range(depth)]


def _rms(v) -> float:
    return math.sqrt(sum(t * t for t in v) / len(v))


def attention(block: Block, x) -> list:
    d = len(x)
    s = 1.0 / math.sqrt(d)
    return [math.tanh(sum(w * t for w, t in zip(row, x)) * s)
            for row in block.w_v]


def mlp(block: Block, h) -> list:
    d = len(h)
    hidden = len(block.w_1)
    s1 = math.sqrt(2.0 / d)          # He scaling keeps ReLU RMS ~ input
    act = [max(0.0, sum(w * t for w, t in zip(row, h)) * s1)
           for row in block.w_1]
    s2 = 1.0 / math.sqrt(hidden)
    return [sum(w * t for w, t in zip(row, act)) * s2
            for row in block.w_2]


def simulate(blocks, scheme: str, mode: str, c: float = 1.0,
             seed: int = 0) -> DepthMetrics:
    """Propagate one residual stream through pre-generated blocks."""
    depth = len(blocks)
    dim = len(blocks[0].w_v)
    a = residual_scale(scheme, depth)
    coeff = interaction_coeff(scheme, depth, mode, c)
    rng = random.Random(seed + 7919)
    x = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    sum_i = [0.0] * dim
    sum_a = [0.0] * dim
    sum_m = [0.0] * dim
    per_block = 0.0
    input_rms = 0.0
    max_stream = _rms(x)
    for block in blocks:
        att = attention(block, x)
        h = [xi + coeff * ai for xi, ai in zip(x, att)]
        m_h = mlp(block, h)
        m_x = mlp(block, x)
        inter = [u - v for u, v in zip(m_h, m_x)]
        per_block += _rms(inter)
        input_rms += _rms(h)
        for i in range(dim):
            sum_i[i] += inter[i]
            sum_a[i] += att[i]
            sum_m[i] += m_x[i]
        x = [xi + a * ai + a * mi for xi, ai, mi in zip(x, att, m_h)]
        max_stream = max(max_stream, _rms(x))
    mean_block = per_block / depth
    coherence = (_rms(sum_i) / (math.sqrt(depth) * mean_block)
                 if mean_block > 0 else 0.0)
    return DepthMetrics(
        depth=depth, scheme=scheme, mode=mode, coeff=coeff,
        accumulated_rms=a * _rms(sum_i),
        per_block_rms=mean_block,
        coherence=coherence,
        final_rms=_rms(x),
        max_stream_rms=max_stream,
        mean_input_rms=input_rms / depth,
        attention_term_rms=a * _rms(sum_a),
        mlp_term_rms=a * _rms(sum_m),
    )


def run_depth(depth: int, scheme: str, mode: str, seeds=(0, 1, 2, 3),
              c: float = 1.0, dim: int = 16, hidden: int = 24) -> dict:
    """Mean metrics over seeds; blocks shared across calls by seed."""
    rows = [simulate(make_blocks(depth, s, dim, hidden), scheme, mode,
                     c=c, seed=s) for s in seeds]
    keys = ("accumulated_rms", "per_block_rms", "coherence", "final_rms",
            "max_stream_rms", "mean_input_rms", "attention_term_rms",
            "mlp_term_rms")
    out = {k: sum(getattr(r, k) for r in rows) / len(rows) for k in keys}
    out["coeff"] = rows[0].coeff
    return out


def fit_slope(depths, values) -> float:
    """Least-squares slope of log(value) vs log(depth)."""
    pts = [(math.log(d), math.log(v)) for d, v in zip(depths, values)
           if v > 0]
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


# --- coefficient sensitivity: signal-plus-noise task -------------------
# The interaction term must deliver a target signal of size 1; using
# coefficient c delivers gain*g*c of signal but also injects noise
# proportional to c (attention output is not pure signal).  MSE(c) is
# U-shaped with an interior optimum that moves with gain and noise --
# the toy version of "gains are sensitive to the interaction
# coefficient" and of the best c varying with depth/training.

def coeff_mse(c: float, gain: float = 1.0, noise: float = 0.5) -> float:
    return (1.0 - gain * c) ** 2 + (noise * c) ** 2


def optimal_coeff(gain: float = 1.0, noise: float = 0.5) -> float:
    return gain / (gain * gain + noise * noise)


# --- gates: representing a signed optimal coefficient ------------------
# Each block/token has an optimal coefficient c* (signed: attention
# sometimes should reinforce, sometimes oppose the MLP input) and the
# gate sees a noisy signal s correlated with c*.  Gate families map
# s -> c with one fitted scale; sigmoid can only output (0, scale),
# linear is unbounded both ways, signed SiLU (s*sigmoid(s)) is
# positive-unbounded but negative only down to about -0.278*scale.

def _sigmoid(t: float) -> float:
    if t < -60:
        return 0.0
    if t > 60:
        return 1.0
    return 1.0 / (1.0 + math.exp(-t))


def gate_value(gate: str, s: float, scale: float = 1.0) -> float:
    if gate == "sigmoid":
        return scale * _sigmoid(s)
    if gate == "linear":
        return scale * s
    if gate == "signed_silu":
        return scale * s * _sigmoid(s)
    if gate == "fixed":
        return scale
    raise ValueError(f"unknown gate {gate!r}")


def gate_fit(gate: str, neg_frac: float = 0.4, signal_noise: float = 0.5,
             n: int = 4000, seed: int = 0) -> dict:
    """Best-scale MSE of a gate family against signed optimal c*.

    c* = +/-1 with P(negative) = neg_frac (magnitude jittered);
    signal s = c* + noise.  Scale is fitted by golden search on MSE,
    so families compete on shape, not on a hand-picked scale.
    """
    rng = random.Random(seed)
    pairs = []
    for _ in range(n):
        sign = -1.0 if rng.random() < neg_frac else 1.0
        c_star = sign * (0.7 + 0.6 * rng.random())
        pairs.append((c_star + rng.gauss(0.0, signal_noise), c_star))

    def mse(scale: float) -> float:
        return sum((gate_value(gate, s, scale) - c) ** 2
                   for s, c in pairs) / n

    lo, hi = 0.0, 4.0
    for _ in range(60):
        m1 = lo + 0.382 * (hi - lo)
        m2 = lo + 0.618 * (hi - lo)
        if mse(m1) < mse(m2):
            hi = m2
        else:
            lo = m1
    scale = 0.5 * (lo + hi)
    neg = [(s, c) for s, c in pairs if c < 0]
    return {
        "mse": mse(scale),
        "scale": scale,
        "neg_mse": (sum((gate_value(gate, s, scale) - c) ** 2
                        for s, c in neg) / len(neg)) if neg else 0.0,
        "mean_gate": sum(gate_value(gate, s, scale) for s, _ in pairs) / n,
        "frac_negative_gate": sum(1 for s, _ in pairs
                                  if gate_value(gate, s, scale) < 0) / n,
    }
