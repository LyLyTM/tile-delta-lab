"""Defect-adaptive reanchoring for cached trajectory evaluations.

Simulation of the mechanism in DARC (arXiv:2612.29444, 17/12/2026):
a sampling trajectory needs many expensive field evaluations; caching
skips some, but each approximate output alters the subsequent trajectory
and its error is unobservable exactly when the evaluation is skipped.
DARC uses every fresh evaluation twice -- as an anchor for predicting
complete outputs, and as feedback (the pre-call forecast error, the
"defect") that calibrates how much accumulated exposure to tolerate
before reanchoring.  The authors report a routing signal with Spearman
rho=0.95 against their own reuse error (prior caches <=0.50), 2.4-3.0x
end-to-end speedup and 59-70% lower energy on a Jetson AGX Thor.

Here the expensive field is a synthetic ODE right-hand side whose speed
varies along the trajectory (slow phases and fast bursts, like a
denoising schedule whose latent moves unevenly).  Strategies either
evaluate every step (reference), reuse/extrapolate on a fixed interval,
or reanchor adaptively when a calibrated exposure signal crosses a
threshold.  Pure Python, no dependencies.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


# ---------------------------------------------------------------- field

@dataclass
class FieldConfig:
    dim: int = 8
    steps: int = 320
    dt: float = 0.03
    stiffness: float = 1.0       # pull toward the moving centre
    rotation: float = 0.5        # rotational component around centre
    centre_radius: float = 1.5
    burst_speed: float = 4.0     # centre/rotation speed multiplier in bursts
    burst_fraction: float = 0.25  # share of the trajectory spent bursting
    burst_count: int = 3
    nonlinear: float = 0.35      # tanh coupling strength
    seed: int = 0


class Field:
    """Expensive field f(x, t): x tracks a moving centre with rotation.

    The centre's phase advances at a time-varying speed: slow most of
    the time, fast during bursts.  ``homogeneous=True`` removes the
    bursts (constant speed), the control condition where adaptivity
    should have nothing to exploit.
    """

    def __init__(self, cfg: FieldConfig, homogeneous: bool = False,
                 speed_shift_at: float | None = None,
                 speed_shift_factor: float = 2.0):
        self.cfg = cfg
        rng = random.Random(cfg.seed)
        d = cfg.dim
        self.radii = [cfg.centre_radius * (0.6 + 0.8 * rng.random())
                      for _ in range(d)]
        self.phases = [rng.uniform(0, 2 * math.pi) for _ in range(d)]
        self.freqs = [0.7 + 0.6 * rng.random() for _ in range(d)]
        # coupling matrix for the tanh term (fixed, small)
        self.couple = [[rng.gauss(0, 1.0 / math.sqrt(d)) for _ in range(d)]
                       for _ in range(d)]
        self.homogeneous = homogeneous
        self.speed_shift_at = speed_shift_at
        self.speed_shift_factor = speed_shift_factor
        # burst windows in normalised time, evenly spread
        self.bursts = []
        if not homogeneous and cfg.burst_count > 0:
            width = cfg.burst_fraction / cfg.burst_count
            for i in range(cfg.burst_count):
                start = (i + 0.5) / cfg.burst_count - width / 2
                self.bursts.append((start, start + width))
        # precompute phase phi(t) by integrating speed(t)
        self._phi = [0.0] * (cfg.steps + 1)
        for s in range(cfg.steps):
            self._phi[s + 1] = self._phi[s] + self.speed(s) * cfg.dt

    def speed(self, step: int) -> float:
        cfg = self.cfg
        u = step / cfg.steps
        v = 1.0
        for a, b in self.bursts:
            if a <= u < b:
                v = cfg.burst_speed
                break
        if self.speed_shift_at is not None and u >= self.speed_shift_at:
            v *= self.speed_shift_factor
        return v

    def centre(self, step: int) -> list[float]:
        phi = self._phi[step]
        return [self.radii[i] * math.sin(self.freqs[i] * phi + self.phases[i])
                for i in range(self.cfg.dim)]

    def __call__(self, x: list[float], step: int) -> list[float]:
        cfg = self.cfg
        c = self.centre(step)
        v = self.speed(step)
        out = []
        for i in range(cfg.dim):
            rot = (x[i - 1] - c[i - 1]) if i % 2 == 1 else -(x[i + 1] - c[i + 1])
            coup = sum(self.couple[i][j] * math.tanh(x[j])
                       for j in range(cfg.dim))
            out.append(-cfg.stiffness * (x[i] - c[i])
                       + cfg.rotation * v * rot
                       + cfg.nonlinear * coup)
        return out

    def initial_state(self) -> list[float]:
        rng = random.Random(self.cfg.seed + 999)
        c = self.centre(0)
        return [c[i] + rng.gauss(0, 0.8) for i in range(self.cfg.dim)]


def _norm(v: list[float]) -> float:
    return math.sqrt(sum(a * a for a in v))


def _dist(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


# ------------------------------------------------------------ predictors

def predict(anchors: list[tuple[int, list[float]]], step: int,
            order: int) -> list[float]:
    """Predict f at ``step`` from recent anchors (step, f) pairs.

    order 0 = hold last output, 1 = linear extrapolation from the last
    two anchors, 2 = quadratic (Lagrange) from the last three.  Falls
    back to the highest order the anchor history supports.
    """
    if not anchors:
        raise ValueError("need at least one anchor")
    order = min(order, len(anchors) - 1)
    if order == 0:
        return list(anchors[-1][1])
    pts = anchors[-(order + 1):]
    dim = len(pts[0][1])
    out = [0.0] * dim
    for i, (ti, fi) in enumerate(pts):
        w = 1.0
        for j, (tj, _) in enumerate(pts):
            if i != j:
                w *= (step - tj) / (ti - tj)
        for k in range(dim):
            out[k] += w * fi[k]
    return out


# ------------------------------------------------------------ strategies

@dataclass
class RunResult:
    evals: int
    final_error: float          # ||x_final - x_final_reference||
    max_deviation: float        # max over steps of ||x - x_reference||
    mean_reuse_error: float     # mean ||f_true - f_hat|| on skipped steps
    max_reuse_error: float
    # per skipped step: (signal dict, true reuse error) for routing analysis
    signal_log: list = field(default_factory=list)
    defects: list = field(default_factory=list)  # forecast error at reanchor


def reference_trajectory(fld: Field) -> list[list[float]]:
    cfg = fld.cfg
    x = fld.initial_state()
    traj = [list(x)]
    for s in range(cfg.steps):
        f = fld(x, s)
        x = [x[i] + cfg.dt * f[i] for i in range(cfg.dim)]
        traj.append(list(x))
    return traj


def run_strategy(fld: Field, ref: list[list[float]], *,
                 mode: str = "adaptive",
                 interval: int = 4,
                 order: int = 1,
                 tau: float = 0.35,
                 calibrate: bool = True,
                 initial_scale: float = 1.0,
                 max_interval: int = 32,
                 signal: str = "exposure") -> RunResult:
    """Simulate one caching strategy along the trajectory.

    mode="full": evaluate every step.  mode="fixed": evaluate every
    ``interval`` steps.  mode="adaptive": skip while the routing
    ``signal`` stays below ``tau``; the exposure signal accumulates
    ``scale * ||dx||`` per skipped step, where ``scale`` is recalibrated
    from the defect observed at each reanchor (unless calibrate=False,
    which freezes it at ``initial_scale`` -- the miscalibrated control).
    """
    cfg = fld.cfg
    x = fld.initial_state()
    anchors: list[tuple[int, list[float]]] = []
    anchor_x: list[float] | None = None
    exposure = 0.0
    scale = initial_scale
    evals = 0
    max_dev = 0.0
    reuse_errors: list[float] = []
    signal_log: list = []
    defects: list[float] = []

    for s in range(cfg.steps):
        # decide: evaluate or predict?
        if mode == "full" or not anchors:
            do_eval = True
        elif mode == "fixed":
            do_eval = (s - anchors[-1][0]) >= interval
        elif mode == "adaptive":
            age = s - anchors[-1][0]
            if age >= max_interval:
                do_eval = True
            elif signal == "exposure":
                do_eval = scale * exposure >= tau
            elif signal == "age":
                do_eval = age >= max(1, round(tau))
            elif signal == "latent":
                do_eval = _dist(x, anchor_x) >= tau
            elif signal == "predicted_change":
                f_hat = predict(anchors, s, order)
                do_eval = _dist(f_hat, anchors[-1][1]) >= tau
            else:
                raise ValueError(f"unknown signal {signal!r}")
        else:
            raise ValueError(f"unknown mode {mode!r}")

        f_hat = predict(anchors, s, order) if anchors else None
        if do_eval:
            f_true = fld(x, s)
            evals += 1
            if f_hat is not None and s > anchors[-1][0]:
                defect = _dist(f_true, f_hat)
                defects.append(defect)
                if calibrate and exposure > 1e-9:
                    observed = defect / exposure
                    # EMA in log space: scale is a positive rate
                    scale = math.exp(0.5 * math.log(scale)
                                     + 0.5 * math.log(max(observed, 1e-9)))
            anchors.append((s, f_true))
            if len(anchors) > 4:
                anchors.pop(0)
            anchor_x = list(x)
            exposure = 0.0
            f_use = f_true
        else:
            f_use = f_hat
            # offline-only bookkeeping: the true reuse error is exactly
            # what a real cache cannot observe on a skipped step
            f_true = fld(x, s)
            err = _dist(f_true, f_use)
            reuse_errors.append(err)
            signal_log.append(({
                "age": s - anchors[-1][0],
                "latent": _dist(x, anchor_x),
                "predicted_change": _dist(f_use, anchors[-1][1]),
                "exposure": scale * exposure,
                "speed": fld.speed(s),
            }, err))

        x_new = [x[i] + cfg.dt * f_use[i] for i in range(cfg.dim)]
        exposure += _dist(x_new, x)
        x = x_new
        max_dev = max(max_dev, _dist(x, ref[s + 1]))

    return RunResult(
        evals=evals,
        final_error=_dist(x, ref[-1]),
        max_deviation=max_dev,
        mean_reuse_error=(sum(reuse_errors) / len(reuse_errors)
                          if reuse_errors else 0.0),
        max_reuse_error=max(reuse_errors) if reuse_errors else 0.0,
        signal_log=signal_log,
        defects=defects,
    )


# --------------------------------------------------------------- analysis

def spearman(xs: list[float], ys: list[float]) -> float:
    """Spearman rank correlation (average ranks for ties)."""
    if len(xs) != len(ys) or len(xs) < 3:
        raise ValueError("need >=3 paired samples")

    def ranks(vals: list[float]) -> list[float]:
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        r = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx)
                    * sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else 0.0


def implied_fixed_fraction(speedup: float, eval_fraction: float) -> float:
    """Invert end-to-end speedup: 1/S = phi + (1-phi)*eval_fraction."""
    if speedup <= 0 or not 0 <= eval_fraction < 1:
        raise ValueError("bad inputs")
    return (1.0 / speedup - eval_fraction) / (1.0 - eval_fraction)


def aggregate(results: list[RunResult]) -> dict:
    n = len(results)
    return {
        "evals": sum(r.evals for r in results) / n,
        "final_error": sum(r.final_error for r in results) / n,
        "max_deviation": sum(r.max_deviation for r in results) / n,
        "mean_reuse_error": sum(r.mean_reuse_error for r in results) / n,
        "max_reuse_error": sum(r.max_reuse_error for r in results) / n,
    }


def run_many(seeds, homogeneous: bool = False, speed_shift_at=None,
             speed_shift_factor: float = 2.0, **kwargs) -> dict:
    results = []
    for seed in seeds:
        cfg = FieldConfig(seed=seed)
        fld = Field(cfg, homogeneous=homogeneous,
                    speed_shift_at=speed_shift_at,
                    speed_shift_factor=speed_shift_factor)
        ref = reference_trajectory(fld)
        results.append(run_strategy(fld, ref, **kwargs))
    return aggregate(results)
