"""Benchmark: append-observational distortion (AOD-style, arXiv:2612.27765).

8 tables: common-scale invariance, strategy x append share, mean-like
fraction, lambda sweep, append lever, budget, block independence vs
shared-codebook correlation, implied partition share of the reported
10-12% KL reduction.  32 history blocks, 64-bit budget (2 bits/block)
unless stated, 16 seeds, 250 trials/cell.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tile_delta.append_distortion import (
    alloc_uniform,
    common_scale_error,
    implied_partition_share,
    make_blocks,
    simulate,
    strategy_bits,
)

SEEDS = 16
TRIALS = 250


def run(strategy, share=0.3, lever=1.5, mlf=0.4, lam=1.0, budget=64):
    av = tuple(lever if d == 0 else 0.0 for d in range(8))
    cur = fut = pv = 0.0
    for seed in range(SEEDS):
        blocks = make_blocks(seed=seed, mean_like_frac=mlf)
        bits = strategy_bits(blocks, budget, strategy, lam=lam,
                             append_share=share, append_value=av)
        r = simulate(blocks, bits, append_share=share, append_value=av,
                     trials=TRIALS, seed=seed)
        cur += r["current_mse"]
        fut += r["future_mse"]
        pv += r["log_partition_var"]
    return cur / SEEDS, fut / SEEDS, pv / SEEDS


print("== 1. Common-scale history mis-scaling: invisible now, exposed on append ==")
print("scale  share=0  0.1     0.3     0.5     0.8   (lever 1.5)")
for scale in (0.8, 0.9, 1.1, 1.2, 1.5):
    row = [common_scale_error(scale, s, 1.5) for s in (0, 0.1, 0.3, 0.5, 0.8)]
    print(f"{scale:.1f}    " + "  ".join(f"{e:.4f}" for e in row))

print("\n== 2. Strategy x append share (mean-like frac 0.4): current/future MSE, log-partition var ==")
for share in (0.0, 0.3, 0.5, 0.8):
    cells = []
    for strat in ("uniform", "current", "aod", "partition", "oracle"):
        cur, fut, pv = run(strat, share=share)
        cells.append(f"{strat} {cur:.5f}/{fut:.5f}/{pv:.4f}")
    print(f"share={share}: " + "  ".join(cells))

print("\n== 3. Mean-like fraction (share 0.8): AOD/current future-MSE ratio ==")
for mlf in (0.0, 0.2, 0.4, 0.6, 0.8):
    _, fc, _ = run("current", share=0.8, mlf=mlf)
    ca, fa, _ = run("aod", share=0.8, mlf=mlf)
    cc, _, _ = run("current", share=0.8, mlf=mlf)
    print(f"mlf={mlf}: future ratio {fa/fc:.3f}  current ratio {ca/cc:.3f}")

print("\n== 4. Lambda sweep (share 0.3, mlf 0.4) ==")
for lam in (0.0, 0.3, 1.0, 3.0, 10.0, 30.0):
    cur, fut, pv = run("aod", lam=lam)
    print(f"lam={lam}: current {cur:.5f} future {fut:.5f} partvar {pv:.4f}")

print("\n== 5. Append lever (share 0.3): future MSE current vs AOD vs oracle ==")
for lever in (0.0, 0.5, 1.5, 3.0):
    _, fc, _ = run("current", lever=lever)
    _, fa, _ = run("aod", lever=lever)
    _, fo, _ = run("oracle", lever=lever)
    print(f"lever={lever}: current {fc:.5f} aod {fa:.5f} oracle {fo:.5f}")

print("\n== 6. Budget (share 0.5): future MSE; 32 = precision floor only ==")
for budget in (32, 48, 64, 96, 128):
    cells = []
    for strat in ("current", "aod", "oracle"):
        _, fut, _ = run(strat, share=0.5, budget=budget)
        cells.append(f"{strat} {fut:.5f}")
    print(f"budget={budget}: " + "  ".join(cells))

print("\n== 7. Block independence: log-partition var vs block count / correlation ==")
for corr in (0.0, 0.5, 1.0):
    cells = []
    for nb in (8, 32, 128):
        total = 0.0
        for seed in range(8):
            blocks = make_blocks(n_blocks=nb, seed=seed)
            r = simulate(blocks, alloc_uniform(nb, 2 * nb), trials=300,
                         seed=seed, correlated=corr)
            total += r["log_partition_var"]
        cells.append(f"n={nb} {total/8:.5f}")
    print(f"corr={corr}: " + "  ".join(cells))

print("\n== 8. Implied partition share of reported KL reduction ==")
for r in (0.10, 0.11, 0.12):
    print(f"KL reduction {r:.0%} -> implied invisible partition share "
          f"{implied_partition_share(r):.0%}")
