"""Trajectory-constrained rescue of weak events (TraCE-style, arXiv:2612.28083).

TraCE's key principle: separate the events that *define* a trajectory
(anchors -- high-confidence detections) from events that may be *assigned*
to it (candidates -- weak detections).  A candidate can enter the final
detection if it is geometrically consistent with an anchor trajectory,
without ever shaping the trajectory that admits it.

This module simulates that assignment layer on synthetic event streams:
tiny targets emit intermittent events, most of them weak; background
activity emits many weak events and a few falsely confident ones.  Three
decoders are compared on identical streams:

- ``threshold``   -- keep every event with score >= tau (score-only).
- ``anchor_only`` -- keep only anchors (score >= anchor_tau).
- ``rescue``      -- link anchors into trajectories, drop spurious
  fragments (too few anchors / too short a span), then admit candidates
  whose position matches the fitted trajectory at their time.
  ``feedback=True`` is the ablation TraCE argues against: admitted
  candidates join the fit and can drag the trajectory.

Pure standard library, deterministic per seed.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Event:
    t: float
    x: float
    y: float
    score: float
    is_target: bool
    track_id: int = -1  # target index, -1 for background


@dataclass(frozen=True)
class StreamConfig:
    width: float = 128.0
    height: float = 96.0
    duration: int = 60  # time steps
    n_targets: int = 3
    speed: float = 1.4  # px per step
    turn_rate: float = 0.0  # rad per step, constant-curvature targets
    emit_prob: float = 0.85  # intermittent target response
    jitter: float = 0.7  # px, event position noise
    anchor_frac: float = 0.35  # fraction of target events that are strong
    noise_per_step: float = 8.0  # background events per step (mean)
    noise_anchor_frac: float = 0.02  # falsely confident background events
    decoy: bool = False  # a line of weak background events diverging from target 0
    decoy_bend: float = 0.06  # rad per step the decoy ray rotates away


def _poisson(rng: random.Random, mean: float) -> int:
    # Knuth; means here are small.
    limit = math.exp(-mean)
    k, p = 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def generate_stream(cfg: StreamConfig, seed: int) -> list[Event]:
    rng = random.Random(seed)
    events: list[Event] = []
    starts = []
    for i in range(cfg.n_targets):
        x = rng.uniform(0.15, 0.45) * cfg.width
        y = rng.uniform(0.15, 0.85) * cfg.height
        heading = rng.uniform(-0.5, 0.5)
        starts.append((x, y, heading))
    decoy_origin = None
    for step in range(cfg.duration):
        t = float(step)
        for i, (sx, sy, heading0) in enumerate(starts):
            # constant-curvature path, integrated in closed form per step
            heading = heading0 + cfg.turn_rate * step
            if abs(cfg.turn_rate) < 1e-9:
                x = sx + cfg.speed * step * math.cos(heading0)
                y = sy + cfg.speed * step * math.sin(heading0)
            else:
                r = cfg.speed / cfg.turn_rate
                x = sx + r * (math.sin(heading) - math.sin(heading0))
                y = sy - r * (math.cos(heading) - math.cos(heading0))
            if i == 0 and step == cfg.duration // 3:
                decoy_origin = (x, y, heading)
            if rng.random() > cfg.emit_prob:
                continue
            strong = rng.random() < cfg.anchor_frac
            score = rng.uniform(0.8, 1.0) if strong else rng.uniform(0.2, 0.6)
            events.append(Event(t, x + rng.gauss(0, cfg.jitter),
                                y + rng.gauss(0, cfg.jitter), score, True, i))
        for _ in range(_poisson(rng, cfg.noise_per_step)):
            strong = rng.random() < cfg.noise_anchor_frac
            score = rng.uniform(0.8, 1.0) if strong else rng.uniform(0.1, 0.55)
            events.append(Event(t, rng.uniform(0, cfg.width),
                                rng.uniform(0, cfg.height), score, False))
        if cfg.decoy and decoy_origin is not None:
            # Weak background events along a ray diverging from target 0:
            # geometrically plausible, gradually leaving the true track.
            ox, oy, heading = decoy_origin
            age = step - cfg.duration // 3
            if age >= 0 and rng.random() < 0.9:
                ang = heading + cfg.decoy_bend * age  # bends away from target
                dist = cfg.speed * age
                events.append(Event(
                    t, ox + dist * math.cos(ang) + rng.gauss(0, 0.4),
                    oy + dist * math.sin(ang) + rng.gauss(0, 0.4),
                    rng.uniform(0.35, 0.6), False))
    events.sort(key=lambda e: (e.t, e.x, e.y))
    return events


@dataclass(frozen=True)
class DecodeConfig:
    anchor_tau: float = 0.75
    candidate_tau: float = 0.25
    gate: float = 6.0  # px, anchor linking gate (scaled by dt, capped)
    radius: float = 2.5  # px, candidate-to-trajectory admission radius
    min_anchors: int = 4  # spatiotemporal fragment filter
    min_span: float = 10.0
    max_extrap: float = 6.0  # steps a candidate may lie outside anchor span
    fit_window: int = 0  # anchors used in the linear fit; 0 = all


@dataclass
class Track:
    anchors: list[Event] = field(default_factory=list)

    def fit(self, window: int = 0) -> tuple[float, float, float, float]:
        """Least-squares x(t), y(t) over (the last ``window``) anchors."""
        pts = self.anchors[-window:] if window else self.anchors
        n = len(pts)
        mt = sum(p.t for p in pts) / n
        mx = sum(p.x for p in pts) / n
        my = sum(p.y for p in pts) / n
        den = sum((p.t - mt) ** 2 for p in pts)
        if den < 1e-9:
            return mx, 0.0, my, 0.0
        vx = sum((p.t - mt) * (p.x - mx) for p in pts) / den
        vy = sum((p.t - mt) * (p.y - my) for p in pts) / den
        return mx - vx * mt, vx, my - vy * mt, vy

    def predict(self, t: float, window: int = 0) -> tuple[float, float]:
        ax, vx, ay, vy = self.fit(window)
        return ax + vx * t, ay + vy * t

    @property
    def t_first(self) -> float:
        return self.anchors[0].t

    @property
    def t_last(self) -> float:
        return self.anchors[-1].t


def link_anchors(events: list[Event], cfg: DecodeConfig) -> list[Track]:
    """Greedy chronological linking of anchors into trajectories."""
    tracks: list[Track] = []
    for ev in sorted((e for e in events if e.score >= cfg.anchor_tau),
                     key=lambda e: e.t):
        best, best_dist = None, math.inf
        for tr in tracks:
            dt = ev.t - tr.t_last
            if dt < 0 or dt > 12:
                continue
            px, py = tr.predict(ev.t, cfg.fit_window)
            dist = math.hypot(ev.x - px, ev.y - py)
            allowed = cfg.gate * min(max(dt, 1.0), 3.0)
            if dist <= allowed and dist < best_dist:
                best, best_dist = tr, dist
        if best is None:
            tracks.append(Track([ev]))
        else:
            best.anchors.append(ev)
    return tracks


def decode_threshold(events: list[Event], tau: float) -> set[int]:
    return {i for i, e in enumerate(events) if e.score >= tau}


def decode_anchor_only(events: list[Event], cfg: DecodeConfig) -> set[int]:
    return decode_threshold(events, cfg.anchor_tau)


def decode_rescue(events: list[Event], cfg: DecodeConfig,
                  feedback: bool = False) -> set[int]:
    """Anchors of surviving tracks + geometrically consistent candidates.

    With ``feedback=False`` (TraCE's rule) candidates never enter the fit.
    With ``feedback=True`` admitted candidates are appended to the track
    and refit before the next candidate is judged (chronological order).
    """
    index = {id(e): i for i, e in enumerate(events)}
    tracks = [tr for tr in link_anchors(events, cfg)
              if len(tr.anchors) >= cfg.min_anchors
              and tr.t_last - tr.t_first >= cfg.min_span]
    kept: set[int] = set()
    for tr in tracks:
        for a in tr.anchors:
            kept.add(index[id(a)])
    candidates = sorted(
        (e for e in events if cfg.candidate_tau <= e.score < cfg.anchor_tau),
        key=lambda e: e.t)
    for cand in candidates:
        for tr in tracks:
            if not (tr.t_first - cfg.max_extrap <= cand.t
                    <= tr.t_last + cfg.max_extrap):
                continue
            px, py = tr.predict(cand.t, cfg.fit_window)
            if math.hypot(cand.x - px, cand.y - py) <= cfg.radius:
                kept.add(index[id(cand)])
                if feedback:
                    tr.anchors.append(cand)
                    tr.anchors.sort(key=lambda e: e.t)
                break
    return kept


@dataclass(frozen=True)
class EventMetrics:
    precision: float
    recall: float
    f1: float
    kept: int
    false_kept: int


def evaluate(events: list[Event], kept: set[int]) -> EventMetrics:
    tp = sum(1 for i in kept if events[i].is_target)
    fp = len(kept) - tp
    total_target = sum(1 for e in events if e.is_target)
    precision = tp / len(kept) if kept else 0.0
    recall = tp / total_target if total_target else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall > 0 else 0.0)
    return EventMetrics(precision, recall, f1, len(kept), fp)


evaluate_events = evaluate
