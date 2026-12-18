"""Rank-one lifting vs multi-head routing along a camera ray.

Simulation of the mechanism behind RayLift (arXiv:2612.26376): standard
Lift-Splat-Shoot lifts one 2D feature ``f`` into 3D by assigning
scalar-weighted copies ``w_d * f`` along each ray, so the per-ray
representation has rank at most one.  RayLift instead learns several
feature heads per ray and routes them to depths with geometry-conditioned
optimal transport.

This module isolates that representational question on synthetic rays.
Each ray crosses ``layers`` occupied depth bins with (usually) different
classes -- a visible foreground object and occluded objects behind it.
The image feature is modelled as

    f = p_fg + leak * mean(p_occluded) + noise

where ``p_c`` are class prototypes and ``leak`` is how much occluded-class
signal context/receptive field smuggles into the visible feature.  Four
decoders turn ``f`` into a class per occupied depth:

- ``rank_one``: voxel feature ``w_d * f`` with a shared prototype
  classifier.  With positive weights and no bias the argmax class is the
  *same at every depth* -- a theorem, not a tuning problem.
- ``rank_one_bias``: adds a per-class bias, so a shrinking ``w_d`` can flip
  the argmax at depth -- but only toward globally favoured classes.
- ``rank_one_neighbours``: aggregates features splatted from neighbouring
  rays; a fraction ``visible_frac`` of neighbours see the occluded class
  directly (the object extends sideways), which is the "additional
  variation from surrounding rays" the paper says rank-one needs.
- ``multi_head``: ``heads`` feature heads routed to depths by a Gaussian
  kernel around estimated layer depths (a stand-in for geometry-conditioned
  optimal-transport routing).  Heads are estimated with noise; routing
  centres are estimated with depth noise.  With fewer heads than layers,
  the deepest layers share the last head (near-to-far assignment).

Everything is pure Python and deterministic per seed.  Numbers measure the
mechanism (when can depth-varying semantics be represented at all, and what
noise breaks it), not accuracy on any real occupancy benchmark.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class RayConfig:
    classes: int = 6
    dim: int = 24
    layers: int = 2            # occupied bins along the ray
    depth_bins: int = 16
    leak: float = 0.3          # occluded signal inside the image feature
    feature_noise: float = 0.25  # std of prototype-score noise
    prototype_corr: float = 0.0  # shared component between class prototypes
    depth_tail: float = 0.15   # rank-one weight at occluded vs foreground bin
    bias_strength: float = 0.0
    visible_frac: float = 0.0  # neighbours seeing occluded class directly
    neighbour_weight: float = 1.0
    heads: int = 2
    head_noise: float = 0.35  # std of prototype-score noise
    routing_noise: float = 0.5   # std of estimated layer depth, in bins
    routing_width: float = 1.5   # Gaussian routing kernel width, in bins
    same_class_frac: float = 0.0  # occluded layers sharing foreground class
    depth_gap: int = 0            # if >0, two layers exactly this many bins apart
    depth_aware_gate: float = -1e9  # min 2nd-class score to switch at depth


@dataclass(frozen=True)
class Ray:
    classes: tuple[int, ...]   # class per layer, near to far
    depths: tuple[int, ...]    # depth bin per layer, increasing
    feature: tuple[float, ...]


@dataclass(frozen=True)
class RayMetrics:
    rays: int
    layer_acc: tuple[float, ...]  # accuracy per layer index
    all_correct: float            # every layer on the ray correct

    @property
    def foreground_acc(self) -> float:
        return self.layer_acc[0]

    @property
    def occluded_acc(self) -> float:
        return sum(self.layer_acc[1:]) / max(1, len(self.layer_acc) - 1)


def make_prototypes(cfg: RayConfig, seed: int) -> list[tuple[float, ...]]:
    """Unit class prototypes with a shared component of weight sqrt(corr)."""
    rng = random.Random(seed * 7919 + 13)
    shared = [rng.gauss(0.0, 1.0) for _ in range(cfg.dim)]
    sn = math.sqrt(sum(x * x for x in shared))
    shared = [x / sn for x in shared]
    protos = []
    for _ in range(cfg.classes):
        v = [rng.gauss(0.0, 1.0) for _ in range(cfg.dim)]
        # remove shared direction, then mix it back with weight sqrt(corr)
        d = sum(a * b for a, b in zip(v, shared))
        v = [a - d * b for a, b in zip(v, shared)]
        n = math.sqrt(sum(x * x for x in v))
        rho = min(max(cfg.prototype_corr, 0.0), 0.95)
        protos.append(tuple(
            math.sqrt(1.0 - rho) * x / n + math.sqrt(rho) * s
            for x, s in zip(v, shared)
        ))
    return protos


def generate_rays(cfg: RayConfig, seed: int, count: int,
                  protos: list[tuple[float, ...]]) -> list[Ray]:
    rng = random.Random(seed)
    rays = []
    for _ in range(count):
        classes = tuple(rng.sample(range(cfg.classes), cfg.layers))
        if cfg.layers > 1 and rng.random() < cfg.same_class_frac:
            classes = (classes[0],) + tuple(classes[0] for _ in classes[1:])
        # layer depths spread over the bins, strictly increasing
        if cfg.depth_gap > 0 and cfg.layers == 2:
            mid = cfg.depth_bins // 2
            depths = (max(0, mid - cfg.depth_gap // 2),
                      min(cfg.depth_bins - 1, mid - cfg.depth_gap // 2 + cfg.depth_gap))
            feat = list(protos[classes[0]])
            for c in classes[1:]:
                for j in range(cfg.dim):
                    feat[j] += cfg.leak * protos[c][j] / (cfg.layers - 1)
            feat = [x + rng.gauss(0.0, cfg.feature_noise) for x in feat]
            rays.append(Ray(classes, depths, tuple(feat)))
            continue
        step = cfg.depth_bins // (cfg.layers + 1)
        depths = tuple(
            min(cfg.depth_bins - 1, step * (i + 1) + rng.randint(-1, 1))
            for i in range(cfg.layers)
        )
        depths = tuple(sorted(set(depths)))
        while len(depths) < cfg.layers:  # keep layers distinct
            depths = tuple(sorted(set(depths) | {rng.randrange(cfg.depth_bins)}))
        feat = list(protos[classes[0]])
        if cfg.layers > 1:
            for c in classes[1:]:
                for j in range(cfg.dim):
                    feat[j] += cfg.leak * protos[c][j] / (cfg.layers - 1)
        feat = [x + rng.gauss(0.0, cfg.feature_noise)
                for x in feat]
        rays.append(Ray(classes, depths, tuple(feat)))
    return rays


def _argmax_class(vec, protos, bias=None) -> int:
    best, best_score = 0, -math.inf
    for c, p in enumerate(protos):
        s = sum(a * b for a, b in zip(vec, p))
        if bias is not None:
            s += bias[c]
        if s > best_score:
            best, best_score = c, s
    return best


def decode_rank_one(ray: Ray, cfg: RayConfig, protos,
                    bias=None) -> tuple[int, ...]:
    """w_d * f at every depth: one shared direction, scalar weights only."""
    out = []
    for i in range(cfg.layers):
        w = 1.0 if i == 0 else cfg.depth_tail
        vec = [w * x for x in ray.feature]
        out.append(_argmax_class(vec, protos, bias))
    return tuple(out)


def decode_rank_one_depth_aware(ray: Ray, cfg: RayConfig, protos) -> tuple[int, ...]:
    """Rank-one feature, but a depth-aware nonlinear decoder.

    The scalar weight magnitude tells the decoder which depth it is at, so
    it can switch rule: foreground = strongest class in ``f``, occluded =
    second-strongest (the leak component).  This is the strongest possible
    reading of a rank-one ray -- it works only if the occluded class left a
    detectable trace in the visible feature at all.
    """
    scores = sorted(
        ((sum(a * b for a, b in zip(ray.feature, p)), c)
         for c, p in enumerate(protos)),
        reverse=True,
    )
    out = [scores[0][1]]
    for i in range(1, cfg.layers):
        score, cls = scores[min(i, len(scores) - 1)]
        # gate: weak second-class evidence -> assume same class continues
        out.append(cls if score >= cfg.depth_aware_gate else scores[0][1])
    return tuple(out)


def decode_rank_one_neighbours(ray: Ray, cfg: RayConfig, protos,
                               rng: random.Random) -> tuple[int, ...]:
    """Rank-one plus splat from neighbours that see occluded classes.

    At layer i>0 the voxel also receives ``neighbour_weight`` times the
    average neighbour feature; a fraction ``visible_frac`` of neighbours
    have that layer's class in plain view, the rest show the foreground
    class.  Neighbour features are noiseless prototypes (their own noise
    averages out over many rays).
    """
    out = [_argmax_class(ray.feature, protos)]
    for i in range(1, cfg.layers):
        w = cfg.depth_tail
        vec = [w * x for x in ray.feature]
        for j in range(cfg.dim):
            vec[j] += cfg.neighbour_weight * (
                cfg.visible_frac * protos[ray.classes[i]][j]
                + (1.0 - cfg.visible_frac) * protos[ray.classes[0]][j]
            )
        out.append(_argmax_class(vec, protos))
    return tuple(out)


def decode_multi_head(ray: Ray, cfg: RayConfig, protos,
                      rng: random.Random) -> tuple[int, ...]:
    """Heads routed to depths by a Gaussian kernel on estimated depths.

    Head k is an estimate of layer k's class prototype (the network has
    learned to emit a head per semantic layer); layers beyond the head
    count reuse the last head.  Routing mixes heads at each true depth
    according to distance from the *estimated* layer centres.
    """
    heads = []
    for k in range(cfg.heads):
        layer = min(k, cfg.layers - 1)
        p = protos[ray.classes[layer]]
        heads.append([
            x + rng.gauss(0.0, cfg.head_noise)
            for x in p
        ])
    centres = []
    for k in range(cfg.heads):
        layer = min(k, cfg.layers - 1)
        centres.append(ray.depths[layer] + rng.gauss(0.0, cfg.routing_noise))
    out = []
    for i in range(cfg.layers):
        d = ray.depths[i]
        weights = [
            math.exp(-((d - c) ** 2) / (2.0 * cfg.routing_width ** 2))
            for c in centres
        ]
        total = sum(weights) or 1.0
        vec = [0.0] * cfg.dim
        for w, h in zip(weights, heads):
            for j in range(cfg.dim):
                vec[j] += (w / total) * h[j]
        out.append(_argmax_class(vec, protos))
    return tuple(out)


def evaluate_rays(rays: list[Ray], predictions: list[tuple[int, ...]]) -> RayMetrics:
    layers = len(rays[0].classes)
    correct = [0] * layers
    all_ok = 0
    for ray, pred in zip(rays, predictions):
        ok = True
        for i in range(layers):
            if pred[i] == ray.classes[i]:
                correct[i] += 1
            else:
                ok = False
        all_ok += ok
    n = len(rays)
    return RayMetrics(n, tuple(c / n for c in correct), all_ok / n)


def run_decoder(name: str, cfg: RayConfig, seed: int = 0,
                count: int = 2000) -> RayMetrics:
    protos = make_prototypes(cfg, seed)
    rays = generate_rays(cfg, seed, count, protos)
    rng = random.Random(seed * 104729 + 7)
    if name == "rank_one":
        preds = [decode_rank_one(r, cfg, protos) for r in rays]
    elif name == "rank_one_bias":
        # one globally favoured class (class 0) gets the bias
        bias = [cfg.bias_strength] + [0.0] * (cfg.classes - 1)
        preds = [decode_rank_one(r, cfg, protos, bias) for r in rays]
    elif name == "depth_aware":
        preds = [decode_rank_one_depth_aware(r, cfg, protos) for r in rays]
    elif name == "neighbours":
        preds = [decode_rank_one_neighbours(r, cfg, protos, rng) for r in rays]
    elif name == "multi_head":
        preds = [decode_multi_head(r, cfg, protos, rng) for r in rays]
    else:
        raise ValueError(f"unknown decoder {name!r}")
    return evaluate_rays(rays, preds)


def lift_cost(cfg: RayConfig, heads: int) -> dict[str, float]:
    """Relative feature traffic of lifting one ray.

    Rank-one stores one feature per ray and splats a scalar per bin;
    multi-head stores ``heads`` features and a routing weight per
    (bin, head) pair.  Voxel aggregation itself is unchanged.
    """
    return {
        "feature_vectors": float(heads),
        "routing_weights": float(cfg.depth_bins * heads),
        "splat_macs_per_bin": float(heads * cfg.dim),
    }
