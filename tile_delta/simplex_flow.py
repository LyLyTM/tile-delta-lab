"""Recovering a class posterior from a simplex-structured flow endpoint.

Simulation of the mechanism behind One Flow, Two Tasks
(arXiv:2612.28154): a label-independent velocity network is trained with
class-dependent Gaussian sources whose means ``c_k`` form a regular
simplex.  For linear interpolation the least-squares velocity target at
the data endpoint is ``x - E[source | x]``, so subtracting the optimal
endpoint prediction from an image yields the posterior-weighted mean of
the class centres,

    m = sum_k p_k c_k ,        p_k = P(class k | x).

With centred simplex centres ``c_k = s (e_k - 1/K)`` the mean is
``m = s (p - 1/K)`` and the posterior is recovered in closed form,
``p = m / s + 1/K`` -- one velocity evaluation, no inverse ODE, no
classification head.  This module isolates that recovery map and asks
where it breaks once the endpoint prediction is imperfect:

- additive endpoint error (isotropic in the ambient space vs aligned
  with the class subspace -- only the subspace component survives
  projection, so a high-dimensional ambient space dilutes isotropic
  error but not class-aligned error);
- shrinkage ``m_hat = alpha m`` (an endpoint loss that underfits):
  argmax is preserved for any ``alpha > 0`` -- a theorem -- but the
  recovered posterior is pulled toward uniform, so calibration, not
  accuracy, pays;
- class-dependent shrinkage / bias (endpoint loss imbalance), which
  *does* flip argmax toward favoured classes;
- centre geometry: regular simplex vs random Gaussian centres vs
  perturbed simplex centres, recovered by least squares; the Gram
  condition number prices the geometry;
- decoders for a noisy mean: raw linear recovery (can leave the
  simplex), Euclidean projection onto the simplex, clip-and-renormalise,
  and temperature-sharpened projection;
- open-set inputs: a class outside the simplex leaves a residual
  orthogonal to the centre subspace, which the recovered posterior
  alone cannot see but the residual norm can.

Everything is pure Python and deterministic per seed.  Numbers measure
the recovery mechanism, not MNIST/CIFAR-10 accuracy of any real model.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


# ---------------------------------------------------------------- centres

def simplex_centers(classes: int, scale: float = 1.0) -> list[list[float]]:
    """Centred regular simplex ``c_k = scale * (e_k - 1/K)`` in R^K."""
    if classes < 2:
        raise ValueError("need at least 2 classes")
    if scale <= 0:
        raise ValueError("scale must be positive")
    return [
        [scale * ((1.0 if i == k else 0.0) - 1.0 / classes) for i in range(classes)]
        for k in range(classes)
    ]


def random_centers(classes: int, dim: int, rng: random.Random,
                   scale: float = 1.0) -> list[list[float]]:
    """Gaussian centres in R^dim, each rescaled to the simplex centre norm."""
    target = scale * math.sqrt(1.0 - 1.0 / classes)
    centers = []
    for _ in range(classes):
        v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        centers.append([x * target / norm for x in v])
    return centers


def perturbed_centers(centers: list[list[float]], delta: float,
                      rng: random.Random) -> list[list[float]]:
    """Centres drifted by Gaussian noise of per-coordinate std ``delta``."""
    return [[x + rng.gauss(0.0, delta) for x in c] for c in centers]


def posterior_mean(p: list[float], centers: list[list[float]]) -> list[float]:
    dim = len(centers[0])
    return [sum(p[k] * centers[k][i] for k in range(len(p))) for i in range(dim)]


# ---------------------------------------------------------------- recovery

def recover_linear(mean: list[float], scale: float = 1.0) -> list[float]:
    """Closed-form inverse for centred simplex centres: p = m/s + 1/K."""
    k = len(mean)
    return [x / scale + 1.0 / k for x in mean]


def project_simplex(v: list[float]) -> list[float]:
    """Euclidean projection onto {p >= 0, sum p = 1} (sort-based, exact)."""
    u = sorted(v, reverse=True)
    css = 0.0
    rho = 0
    for i, x in enumerate(u):
        css += x
        if x - (css - 1.0) / (i + 1) > 0:
            rho = i
    theta = (sum(u[: rho + 1]) - 1.0) / (rho + 1)
    return [max(x - theta, 0.0) for x in v]


def clip_renorm(v: list[float]) -> list[float]:
    clipped = [max(x, 0.0) for x in v]
    total = sum(clipped)
    if total <= 0:
        return [1.0 / len(v)] * len(v)
    return [x / total for x in clipped]


def sharpen(p: list[float], temperature: float) -> list[float]:
    """p^(1/T) renormalised; T<1 sharpens, T>1 flattens."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    w = [max(x, 0.0) ** (1.0 / temperature) for x in p]
    total = sum(w)
    if total <= 0:
        return [1.0 / len(p)] * len(p)
    return [x / total for x in w]


def decode(mean: list[float], scale: float = 1.0, method: str = "project",
           temperature: float = 1.0) -> list[float]:
    raw = recover_linear(mean, scale)
    if method == "linear":
        return raw
    if method == "project":
        return project_simplex(raw)
    if method == "clip":
        return clip_renorm(raw)
    if method == "sharpen":
        return sharpen(project_simplex(raw), temperature)
    raise ValueError(f"unknown method {method!r}")


def solve_linear(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (small dense systems)."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            raise ValueError("singular system")
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (m[i][n] - sum(m[i][j] * x[j] for j in range(i + 1, n))) / m[i][i]
    return x


def gram(centers: list[list[float]]) -> list[list[float]]:
    return [[sum(a * b for a, b in zip(ci, cj)) for cj in centers] for ci in centers]


def recover_least_squares(mean: list[float],
                          centers: list[list[float]]) -> list[float]:
    """Least-squares p for arbitrary centres, with sum(p)=1 as a soft row.

    Solves the KKT system of min ||C^T p - m||^2 s.t. sum p = 1; exact
    when m is a true posterior mean of affinely independent centres.
    """
    g = gram(centers)
    k = len(centers)
    a = [row[:] + [1.0] for row in g] + [[1.0] * k + [0.0]]
    b = [sum(c * x for c, x in zip(centers[i], mean)) for i in range(k)] + [1.0]
    return solve_linear(a, b)[:k]


def gram_condition(centers: list[list[float]]) -> float:
    """Condition number of the centred Gram via Jacobi eigenvalues.

    The simplex Gram s^2(I - J/K) has eigenvalues s^2 (mult. K-1) and 0;
    the zero direction is the sum constraint, so the condition number
    reported is over the nonzero spectrum (the part recovery inverts).
    """
    g = gram(centers)
    n = len(g)
    a = [row[:] for row in g]
    for _ in range(100):
        off = math.sqrt(sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j))
        if off < 1e-12:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-14:
                    continue
                theta = 0.5 * math.atan2(2 * a[p][q], a[q][q] - a[p][p])
                c, s = math.cos(theta), math.sin(theta)
                for i in range(n):
                    aip, aiq = a[i][p], a[i][q]
                    a[i][p] = c * aip - s * aiq
                    a[i][q] = s * aip + c * aiq
                for i in range(n):
                    api, aqi = a[p][i], a[q][i]
                    a[p][i] = c * api - s * aqi
                    a[q][i] = s * api + c * aqi
    eigs = sorted((a[i][i] for i in range(n)), reverse=True)
    positive = [e for e in eigs if e > 1e-9 * max(eigs[0], 1.0)]
    if not positive:
        return float("inf")
    return positive[0] / positive[-1]


def residual_norm(mean: list[float], centers: list[list[float]]) -> float:
    """Distance from mean to the affine hull of the centres (open-set cue)."""
    p = recover_least_squares(mean, centers)
    fitted = posterior_mean(p, centers)
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(mean, fitted)))


# ---------------------------------------------------------------- sampling

def dirichlet_posterior(rng: random.Random, classes: int,
                        alpha: float) -> list[float]:
    xs = [rng.gammavariate(alpha, 1.0) for _ in range(classes)]
    total = sum(xs) or 1.0
    return [x / total for x in xs]


def peaked_posterior(rng: random.Random, classes: int, top: float,
                     alpha: float = 1.0) -> tuple[list[float], int]:
    """True class holds ``top`` mass; the rest is Dirichlet(alpha)."""
    label = rng.randrange(classes)
    rest = dirichlet_posterior(rng, classes - 1, alpha)
    p = []
    it = iter(rest)
    for k in range(classes):
        p.append(top if k == label else (1.0 - top) * next(it))
    return p, label


# ---------------------------------------------------------------- metrics

@dataclass
class RecoveryMetrics:
    n: int = 0
    argmax_acc: float = 0.0      # recovered argmax == true posterior argmax
    label_acc: float = 0.0       # recovered argmax == sampled true label
    l1: float = 0.0              # mean ||p_hat - p||_1
    nll: float = 0.0             # -log p_hat[label], p_hat floored at 1e-9
    brier: float = 0.0
    neg_mass: float = 0.0        # mean sum of negative entries (linear only)
    mean_max: float = 0.0        # mean confidence of recovered posterior


def _argmax(v: list[float]) -> int:
    return max(range(len(v)), key=lambda i: v[i])


def evaluate_recovery(samples: list[tuple[list[float], int]],
                      recovered: list[list[float]]) -> RecoveryMetrics:
    m = RecoveryMetrics(n=len(samples))
    if not samples:
        return m
    for (p, label), q in zip(samples, recovered):
        pred = _argmax(q)
        m.argmax_acc += pred == _argmax(p)
        m.label_acc += pred == label
        m.l1 += sum(abs(a - b) for a, b in zip(p, q))
        m.nll += -math.log(max(q[label], 1e-9))
        m.brier += sum((q[k] - (1.0 if k == label else 0.0)) ** 2
                       for k in range(len(p)))
        m.neg_mass += sum(-x for x in q if x < 0)
        m.mean_max += max(q)
    for field in ("argmax_acc", "label_acc", "l1", "nll", "brier",
                  "neg_mass", "mean_max"):
        setattr(m, field, getattr(m, field) / m.n)
    return m


def corrupt_mean(mean: list[float], rng: random.Random, sigma: float = 0.0,
                 alpha: float = 1.0, bias: list[float] | None = None,
                 quant_step: float = 0.0) -> list[float]:
    """Endpoint-prediction imperfections applied to a posterior mean."""
    out = []
    for i, x in enumerate(mean):
        y = alpha * x + (bias[i] if bias else 0.0)
        if sigma:
            y += rng.gauss(0.0, sigma)
        if quant_step:
            y = round(y / quant_step) * quant_step
        out.append(y)
    return out
