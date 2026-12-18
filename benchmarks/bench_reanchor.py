"""Benchmark: defect-adaptive reanchoring (DARC-style, arXiv:2612.29444).

Synthetic ODE field whose speed bursts along the trajectory; strategies
skip expensive evaluations by predicting from anchors.  24 seeds per
cell unless noted.  Run: python3 benchmarks/bench_reanchor.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tile_delta.reanchor import (
    Field,
    FieldConfig,
    aggregate,
    implied_fixed_fraction,
    reference_trajectory,
    run_many,
    run_strategy,
    spearman,
)

SEEDS = range(24)


def show(label, agg):
    print(f"{label:<34} evals {agg['evals']:7.1f}  final {agg['final_error']:.3f}"
          f"  maxdev {agg['max_deviation']:.3f}"
          f"  reuse {agg['mean_reuse_error']:.3f}"
          f"  reuse_max {agg['max_reuse_error']:.2f}")


print("== 1. Pareto: fixed interval vs adaptive threshold (bursty field) ==")
for k in (2, 3, 4, 6, 8, 12):
    show(f"fixed k={k}", run_many(SEEDS, mode="fixed", interval=k))
for tau in (0.05, 0.1, 0.2, 0.35, 0.6, 1.0, 1.6):
    show(f"adaptive tau={tau}", run_many(SEEDS, mode="adaptive", tau=tau))

print("\n== 2. Routing signals vs true reuse error (Spearman, fixed k=8 log) ==")
logs = []
for seed in SEEDS:
    fld = Field(FieldConfig(seed=seed))
    logs += run_strategy(fld, reference_trajectory(fld),
                         mode="fixed", interval=8).signal_log
errs = [e for _, e in logs]
for name in ("age", "speed", "latent", "exposure", "predicted_change"):
    print(f"  {name:<18} rho = {spearman([d[name] for d, _ in logs], errs):.3f}"
          f"   (n={len(logs)})")

print("\n== 3. Predictor order ==")
for order in (0, 1, 2):
    show(f"fixed k=4 order={order}",
         run_many(SEEDS, mode="fixed", interval=4, order=order))
    show(f"adaptive tau=0.35 order={order}",
         run_many(SEEDS, mode="adaptive", tau=0.35, order=order))

print("\n== 4. Calibration ablation (initial scale wrong by ~20-400x) ==")
for cal, init in ((True, 0.05), (False, 0.05), (True, 20.0), (False, 20.0)):
    show(f"calibrate={cal} init={init}",
         run_many(SEEDS, mode="adaptive", tau=0.35,
                  calibrate=cal, initial_scale=init))

print("\n== 5. Homogeneous field (no bursts: adaptivity premium?) ==")
for k in (2, 4, 8):
    show(f"fixed k={k}", run_many(SEEDS, homogeneous=True,
                                  mode="fixed", interval=k))
for tau in (0.03, 0.05, 0.1, 0.2):
    show(f"adaptive tau={tau}", run_many(SEEDS, homogeneous=True,
                                         mode="adaptive", tau=tau))

print("\n== 6. Regime shift: speed x3 halfway, thresholds tuned before ==")
show("fixed k=4", run_many(SEEDS, speed_shift_at=0.5, speed_shift_factor=3.0,
                           mode="fixed", interval=4))
show("adaptive tau=0.35", run_many(SEEDS, speed_shift_at=0.5,
                                   speed_shift_factor=3.0,
                                   mode="adaptive", tau=0.35))
show("adaptive frozen scale", run_many(SEEDS, speed_shift_at=0.5,
                                       speed_shift_factor=3.0,
                                       mode="adaptive", tau=0.35,
                                       calibrate=False))

print("\n== 7. Burst severity: adaptive budget self-adjusts ==")
for bf, bs in ((0.0, 4.0), (0.25, 2.0), (0.25, 4.0), (0.25, 8.0), (0.5, 4.0)):
    res = []
    for seed in SEEDS:
        fld = Field(FieldConfig(seed=seed, burst_fraction=bf, burst_speed=bs))
        res.append(run_strategy(fld, reference_trajectory(fld),
                                mode="adaptive", tau=0.35))
    show(f"burst_fraction={bf} speed={bs}x", aggregate(res))

print("\n== 8. Inverting DARC's reported speedup ==")
for speedup, eval_frac in ((2.4, 0.30), (3.0, 0.25), (3.0, 0.20), (3.8, 0.20)):
    print(f"  speedup {speedup}x at eval fraction {eval_frac}"
          f" -> implied fixed-cost fraction"
          f" {implied_fixed_fraction(speedup, eval_frac):.3f}")
