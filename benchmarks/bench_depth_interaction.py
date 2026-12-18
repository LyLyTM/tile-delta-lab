"""Benchmark: attention-to-MLP interaction vs depth (Beyond Stability).

Run: python3 benchmarks/bench_depth_interaction.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tile_delta.depth_interaction import (
    GATES,
    coeff_mse,
    fit_slope,
    gate_fit,
    make_blocks,
    optimal_coeff,
    predicted_slope,
    run_depth,
    simulate,
)

SEEDS = (0, 1, 2, 3)
DEPTHS = [4, 8, 16, 32, 64, 128, 256, 512, 1024]
COMBOS = [("depth_mup", "tied"), ("depth_mup", "independent"),
          ("completep", "tied"), ("completep", "independent")]

cache = {}


def get(depth, scheme, mode):
    key = (depth, scheme, mode)
    if key not in cache:
        cache[key] = run_depth(depth, scheme, mode, seeds=SEEDS)
    return cache[key]


def main():
    print("== 1. Accumulated interaction RMS vs depth (4 seeds) ==")
    print("depth " + " ".join(f"{s[:4]}/{m[:4]:>9}" for s, m in COMBOS))
    for L in DEPTHS:
        print(f"{L:5d} " + " ".join(
            f"{get(L, s, m)['accumulated_rms']:13.5f}" for s, m in COMBOS))
    for scheme, mode in COMBOS:
        vals = [get(L, scheme, mode)["accumulated_rms"] for L in DEPTHS]
        print(f"slope {scheme}/{mode}: fitted {fit_slope(DEPTHS, vals):+.3f}"
              f"  incoherent prediction {predicted_slope(scheme, mode):+.2f}")

    print("\n== 2. Independent/tied ratio vs 1/a_L ==")
    for L in DEPTHS:
        rd = (get(L, "depth_mup", "independent")["accumulated_rms"]
              / get(L, "depth_mup", "tied")["accumulated_rms"])
        rc = (get(L, "completep", "independent")["accumulated_rms"]
              / get(L, "completep", "tied")["accumulated_rms"])
        print(f"L={L:5d} depth_mup {rd:8.1f} (sqrt L={L ** 0.5:.1f})"
              f"  completep {rc:8.1f} (L={L})")

    print("\n== 3. Stability: final stream RMS / mean MLP-input RMS ==")
    for L in DEPTHS:
        cells = []
        for scheme, mode in COMBOS:
            r = get(L, scheme, mode)
            cells.append(f"{r['final_rms']:.2f}/{r['mean_input_rms']:.2f}")
        print(f"L={L:5d} " + "  ".join(
            f"{s[:4]}/{m[:4]} {c}" for (s, m), c in zip(COMBOS, cells)))

    print("\n== 4. Coherence of interaction sum (1 = incoherent) ==")
    for L in (16, 64, 256, 1024):
        print(f"L={L:5d} " + "  ".join(
            f"{s[:4]}/{m[:4]} {get(L, s, m)['coherence']:.3f}"
            for s, m in COMBOS))

    print("\n== 5. Independent coefficient c sweep at L=128 ==")
    blocks = [make_blocks(128, s) for s in SEEDS]
    for c in (0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0):
        cells = []
        for scheme in ("depth_mup", "completep"):
            rows = [simulate(b, scheme, "independent", c=c, seed=s)
                    for b, s in zip(blocks, SEEDS)]
            acc = sum(r.accumulated_rms for r in rows) / len(rows)
            fin = sum(r.final_rms for r in rows) / len(rows)
            per = sum(r.per_block_rms for r in rows) / len(rows)
            cells.append(f"acc {acc:.4f} per-block {per:.3f} final {fin:.2f}")
        print(f"c={c:5.3f} depth_mup {cells[0]} | completep {cells[1]}")

    print("\n== 6. Coefficient sensitivity (signal+noise toy) ==")
    for noise in (0.1, 0.3, 0.5, 1.0, 2.0):
        c_star = optimal_coeff(noise=noise)
        print(f"noise {noise:.1f} c* {c_star:.3f} mse(c*) "
              f"{coeff_mse(c_star, noise=noise):.3f} mse(0) "
              f"{coeff_mse(0.0, noise=noise):.3f} mse(1) "
              f"{coeff_mse(1.0, noise=noise):.3f} mse(2) "
              f"{coeff_mse(2.0, noise=noise):.3f}")

    print("\n== 7. Gate families vs fraction of negative optimal c* ==")
    for neg in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        cells = "  ".join(f"{g} {gate_fit(g, neg_frac=neg)['mse']:.3f}"
                           for g in GATES)
        print(f"neg_frac {neg:.1f}  {cells}")

    print("\n== 8. Gate signal noise (neg_frac=0.4) ==")
    for sn in (0.0, 0.25, 0.5, 1.0, 2.0):
        cells = []
        for g in GATES:
            r = gate_fit(g, neg_frac=0.4, signal_noise=sn)
            cells.append(f"{g} mse {r['mse']:.3f} neg {r['neg_mse']:.3f}")
        print(f"signal_noise {sn:.2f}  " + "  ".join(cells))


if __name__ == "__main__":
    main()
