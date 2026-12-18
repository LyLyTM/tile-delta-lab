"""Benchmark: key-selective erasure (Delta-Softmax-style), 8 tables.

Run: python3 benchmarks/bench_delta_softmax.py
"""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tile_delta.delta_softmax import (  # noqa: E402
    STRATEGIES,
    StreamConfig,
    capacity_writes,
    implied_live_frac,
    implied_overwritten_frac,
    overwrites_to_kill,
    run_many,
)

CFG = StreamConfig()
SEEDS = range(4)


def show(res, names=STRATEGIES):
    print(f"{'strategy':<12} {'persist':>8} {'latest':>8} {'stale':>8} "
          f"{'live':>8} {'live%':>7} {'pers_w':>8}")
    for s in names:
        m = res[s]
        print(f"{s:<12} {m.persistent_recall:8.3f} {m.latest_accuracy:8.3f} "
              f"{m.stale_mass:8.3f} {m.live_tokens:8.0f} "
              f"{100 * m.live_frac:6.1f}% {m.persistent_survival:8.3f}")


print("== 1. Strategies on identical streams "
      f"(N={CFG.n_tokens}, filler {CFG.filler_frac}, twin cos {CFG.twin_cos}) ==")
show(run_many(CFG, SEEDS))

print("\n== 2. Threshold tau (kappa=20): twin protection vs kill speed ==")
print(f"{'tau':>6} {'kill_same':>10} {'kill_twin':>10} {'persist':>8} "
      f"{'latest':>8} {'stale':>8} {'live%':>7} {'pers_w':>8}")
for tau in (0.5, 0.7, 0.85, 0.9, 0.95, 0.99):
    m = run_many(CFG, SEEDS, tau=tau)["delta_token"]
    kt = overwrites_to_kill(CFG.twin_cos, tau, 20.0)
    print(f"{tau:6.2f} {overwrites_to_kill(1.0, tau, 20.0):10.2f} "
          f"{kt:10.2f} {m.persistent_recall:8.3f} {m.latest_accuracy:8.3f} "
          f"{m.stale_mass:8.3f} {100 * m.live_frac:6.1f}% "
          f"{m.persistent_survival:8.3f}")

print("\n== 3. Erasure strength kappa (tau=0.9) ==")
print(f"{'kappa':>6} {'kill_same':>10} {'persist':>8} {'latest':>8} "
      f"{'stale':>8} {'live%':>7} {'pers_w':>8}")
for kappa in (1.0, 3.0, 6.0, 12.0, 20.0, 40.0, 80.0):
    m = run_many(CFG, SEEDS, kappa=kappa)["delta_token"]
    print(f"{kappa:6.0f} {overwrites_to_kill(1.0, 0.9, kappa):10.2f} "
          f"{m.persistent_recall:8.3f} {m.latest_accuracy:8.3f} "
          f"{m.stale_mass:8.3f} {100 * m.live_frac:6.1f}% "
          f"{m.persistent_survival:8.3f}")

print("\n== 4. Stream length: persistent recall, delta vs age vs sliding ==")
print(f"{'N':>8} {'append':>8} {'age':>8} {'sliding':>8} {'delta':>8} "
      f"{'delta_live%':>12} {'age_live%':>10}")
for n in (1000, 4000, 16000, 64000):
    cfg = replace(CFG, n_tokens=n)
    res = run_many(cfg, range(2))
    print(f"{n:8d} {res['append'].persistent_recall:8.3f} "
          f"{res['age_decay'].persistent_recall:8.3f} "
          f"{res['sliding'].persistent_recall:8.3f} "
          f"{res['delta_token'].persistent_recall:8.3f} "
          f"{100 * res['delta_token'].live_frac:11.1f}% "
          f"{100 * res['age_decay'].live_frac:9.1f}%")

print("\n== 5. Page alignment: live% by page size and placement ==")
print(f"{'page':>6} {'interleaved':>12} {'clustered':>10} {'token':>8}")
for page in (4, 16, 64, 256):
    inter = run_many(CFG, SEEDS, page=page)
    clust = run_many(CFG, SEEDS, clustered=True, page=page)
    print(f"{page:6d} {100 * inter['delta_page'].live_frac:11.1f}% "
          f"{100 * clust['delta_page'].live_frac:9.1f}% "
          f"{100 * inter['delta_token'].live_frac:7.1f}%")

print("\n== 6. Filler fraction: the floor key-selective erasure cannot cross ==")
print(f"{'filler':>7} {'token_live%':>12} {'page64_live%':>13} "
      f"{'latest':>8} {'persist':>8}")
for ff in (0.0, 0.2, 0.35, 0.6, 0.9):
    cfg = replace(CFG, filler_frac=ff,
                  draft_frac=min(CFG.draft_frac, (1 - ff) / 2))
    res = run_many(cfg, SEEDS)
    print(f"{ff:7.2f} {100 * res['delta_token'].live_frac:11.1f}% "
          f"{100 * res['delta_page'].live_frac:12.1f}% "
          f"{res['delta_token'].latest_accuracy:8.3f} "
          f"{res['delta_token'].persistent_recall:8.3f}")

print("\n== 7. False-erasure capacity (analytic) and twin similarity (sim) ==")
print(f"{'dim':>5} {'tau=0.5':>14} {'tau=0.7':>14} {'tau=0.9':>14} "
      f"{'tau=0.95':>14}   (unrelated writes to halve survival, kappa=20)")
for dim in (8, 16, 32, 64, 128):
    row = [capacity_writes(dim, tau, 20.0) for tau in (0.5, 0.7, 0.9, 0.95)]
    print(f"{dim:5d} " + " ".join(f"{v:14,.0f}" for v in row))
print(f"{'twin_cos':>9} {'persist':>8} {'latest':>8} {'pers_w':>8} {'live%':>7}")
for rho in (0.8, 0.9, 0.94, 0.98, 0.995):
    cfg = replace(CFG, twin_cos=rho)
    m = run_many(cfg, SEEDS)["delta_token"]
    print(f"{rho:9.3f} {m.persistent_recall:8.3f} {m.latest_accuracy:8.3f} "
          f"{m.persistent_survival:8.3f} {100 * m.live_frac:6.1f}%")

print("\n== 8. Inversion of published numbers ==")
print(f"12.0x shrink at 262K -> live fraction {implied_live_frac(12.0):.3f} "
      f"({262144 / 12:,.0f} resident tokens)")
for ff in (0.0, 0.02, 0.05, 0.08, 0.35):
    need = implied_overwritten_frac(12.0, ff)
    txt = "impossible (filler alone exceeds live budget)" if need == float("inf") \
        else f"{100 * need:.1f}% of non-filler must be erased"
    print(f"filler {ff:.2f}: {txt}")
print("2048 MB pool / 262144 tok = 8192 B/tok full; /12 = 683 B/tok resident;")
print("0.0 B/tok marginal requires live count to saturate, i.e. almost every")
print("new token overwrites or closes an old one (filler share -> 0).")
