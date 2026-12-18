"""Benchmark: query-calibrated mixed-precision KV compression (DEFECT-style,
arXiv:2612.22714).  Synthetic pre-RoPE pairs; analytic rate--distortion
curves plus empirical Lloyd codebooks and end-to-end attention error.
Budget anchor: 2.13 bits/element = 4.26 bits/pair (DEFECT's reported BPE).
"""

import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tile_delta.kv_precision import (
    Pair,
    alloc_dp,
    alloc_greedy,
    alloc_waterfill,
    attention_error,
    distortion,
    effective_bpe,
    implied_overhead_bpe,
    make_pairs,
    pair_constant,
    quantize,
    sample_keys,
    scalar_constant,
    strategy_bits,
    train_codebook,
    weighted_error,
)

BPE = 2.13
BITS_PER_PAIR = 2 * BPE


def mean(xs):
    return sum(xs) / len(xs)


def table1_heterogeneity():
    print("== 1. Allocation strategies vs heterogeneity (distortion / full, 64 pairs, "
          f"{BITS_PER_PAIR:.2f} bits/pair, 20 seeds) ==")
    print(f"{'key_spread':>10} {'query_spread':>12} {'uniform':>8} {'key-only':>9} {'query-only':>10}")
    for ks, qs in [(0, 0), (0.5, 0.5), (1.0, 1.0), (1.5, 1.5), (1.0, 0), (0, 1.0), (1.5, 0.5), (0.5, 1.5)]:
        ratios = {s: [] for s in ("uniform", "key", "query")}
        for seed in range(20):
            pairs = make_pairs(64, seed=seed, key_spread=ks, query_spread=qs)
            consts = [pair_constant(p) for p in pairs]
            budget = 64 * BITS_PER_PAIR
            full = distortion(consts, strategy_bits(pairs, budget, "full"))
            for s in ratios:
                ratios[s].append(distortion(consts, strategy_bits(pairs, budget, s)) / full)
        print(f"{ks:>10} {qs:>12} {mean(ratios['uniform']):>8.3f} "
              f"{mean(ratios['key']):>9.3f} {mean(ratios['query']):>10.3f}")


def table2_bpe_sweep():
    print("\n== 2. Rate--distortion: distortion ratio uniform/full and key-only/full vs BPE "
          "(spread 1.0/1.0) ==")
    print(f"{'BPE':>5} {'uniform/full':>13} {'key/full':>9} {'full distortion':>16}")
    for bpe in (1.0, 1.5, 2.13, 3.0, 4.0):
        ru, rk, df = [], [], []
        for seed in range(20):
            pairs = make_pairs(64, seed=seed, key_spread=1.0, query_spread=1.0)
            consts = [pair_constant(p) for p in pairs]
            budget = 64 * 2 * bpe
            full = distortion(consts, strategy_bits(pairs, budget, "full"))
            ru.append(distortion(consts, strategy_bits(pairs, budget, "uniform")) / full)
            rk.append(distortion(consts, strategy_bits(pairs, budget, "key")) / full)
            df.append(full)
        print(f"{bpe:>5} {mean(ru):>13.3f} {mean(rk):>9.3f} {mean(df):>16.4f}")


def table3_pair_vs_scalar():
    print("\n== 3. Pair VQ vs per-dimension scalar vs unweighted VQ "
          "(constant ratio, analytic, 20 seeds) ==")
    print(f"{'aniso':>6} {'alignment':>10} {'scalar/pair':>12} {'unweighted/weighted':>20}")
    for aniso in (1.0, 4.0, 16.0):
        for alignment, label in ((1.0, "aligned"), (0.0, "random"), (-1.0, "crossed")):
            rs, ru = [], []
            for seed in range(20):
                pairs = make_pairs(64, seed=seed, key_aniso=aniso, query_aniso=aniso,
                                   alignment=alignment)
                pc = sum(pair_constant(p) for p in pairs)
                rs.append(sum(scalar_constant(p) for p in pairs) / pc)
                ru.append(sum(pair_constant(p, weighted=False) for p in pairs) / pc)
            print(f"{aniso:>6} {label:>10} {mean(rs):>12.3f} {mean(ru):>20.3f}")


def table4_empirical_codebooks():
    print("\n== 4. Empirical Lloyd codebooks, one anisotropic pair "
          "(key var 8/0.5, query energy 10 aniso 16, misaligned) ==")
    pair = Pair(key_var=(8.0, 0.5), key_angle=0.7, query_energy=10.0,
                query_aniso=16.0, query_angle=1.9)
    rng = random.Random(0)
    calib = sample_keys(pair, 2000, rng)
    test = sample_keys(pair, 2000, rng)
    weight = pair.weight()
    print(f"{'bits/pair':>9} {'unweighted err':>15} {'weighted err':>13} {'ratio':>7} {'err halving':>12}")
    prev = None
    for bits in (0, 2, 4, 6):
        cb_u = train_codebook(calib, bits, seed=3)
        cb_w = train_codebook(calib, bits, weight=weight, seed=3)
        err_u = weighted_error(test, quantize(test, cb_u), weight)
        err_w = weighted_error(test, quantize(test, cb_w, weight=weight), weight)
        halving = f"{prev / err_w:.2f}x/2bit" if prev else "-"
        print(f"{bits:>9} {err_u:>15.4f} {err_w:>13.4f} {err_u / err_w:>7.2f} {halving:>12}")
        prev = err_w


def table5_integer_allocation():
    print("\n== 5. Integer allocation: DP (global solver) vs greedy vs rounded water-fill "
          "vs uniform (distortion/full-continuous, 64 pairs) ==")
    print(f"{'BPE':>5} {'DP':>7} {'greedy':>8} {'rounded':>8} {'uniform-int':>12} {'pairs at 0 bit (DP)':>20}")
    for bpe in (1.0, 2.13, 4.0):
        rd, rg, rr, ru, zeros = [], [], [], [], []
        for seed in range(20):
            pairs = make_pairs(64, seed=seed, key_spread=1.0, query_spread=1.0)
            consts = [pair_constant(p) for p in pairs]
            budget = round(64 * 2 * bpe)
            curves = [[a * 2.0 ** (-b) for b in range(25)] for a in consts]
            cont = distortion(consts, alloc_waterfill(consts, float(budget)))
            dp_bits = alloc_dp(curves, budget)
            greedy_bits = alloc_greedy(curves, budget)
            wf = alloc_waterfill(consts, float(budget))
            rounded = [int(round(b)) for b in wf]
            # fix rounding drift on the largest-constant pair
            drift = budget - sum(rounded)
            rounded[max(range(64), key=lambda i: consts[i])] += drift
            uniform_bits = [budget // 64 + (1 if i < budget % 64 else 0) for i in range(64)]
            for acc, bits in ((rd, dp_bits), (rg, greedy_bits), (rr, rounded), (ru, uniform_bits)):
                acc.append(sum(curves[i][b] for i, b in enumerate(bits)) / cont)
            zeros.append(sum(1 for b in dp_bits if b == 0))
        print(f"{bpe:>5} {mean(rd):>7.3f} {mean(rg):>8.3f} {mean(rr):>8.3f} "
              f"{mean(ru):>12.3f} {mean(zeros):>20.1f}")


def table6_end_to_end():
    print("\n== 6. End-to-end attention (16 pairs, 128 tokens, 24 queries, "
          f"~{BPE} BPE, empirical codebooks) ==")
    pairs = make_pairs(16, seed=5, key_spread=1.0, query_spread=1.0)
    budget = round(16 * BITS_PER_PAIR)
    consts = [pair_constant(p) for p in pairs]
    curves = [[a * 2.0 ** (-b) for b in range(9)] for a in consts]
    configs = [
        ("uniform bits, unweighted cb", [budget // 16] * 16, False),
        ("uniform bits, weighted cb", [budget // 16] * 16, True),
        ("DP allocation, weighted cb", alloc_dp(curves, budget), True),
        ("DP allocation, unweighted cb", alloc_dp(curves, budget), False),
    ]
    print(f"{'config':>32} {'logit RMSE':>11} {'softmax KL':>11} {'top1 flip':>10}")
    for label, bits, weighted in configs:
        res = attention_error(pairs, bits, n_tokens=128, n_queries=24, seed=7,
                              calib_keys=600, weighted_codebooks=weighted)
        print(f"{label:>32} {res['logit_rmse']:>11.4f} {res['softmax_kl']:>11.5f} "
              f"{res['top1_flip']:>10.3f}")


def table7_calibration_shift():
    print("\n== 7. Calibration shift: allocation from stale query energies, "
          "true energies perturbed lognormal(sigma) (distortion/oracle) ==")
    print(f"{'sigma_shift':>11} {'stale-full':>11} {'key-only':>9} {'uniform':>8}")
    for sigma in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0):
        rs, rk, ru = [], [], []
        for seed in range(20):
            pairs = make_pairs(64, seed=seed, key_spread=1.0, query_spread=1.0)
            rng = random.Random(1000 + seed)
            true_pairs = [
                Pair(p.key_var, p.key_angle,
                     p.query_energy * math.exp(rng.gauss(0, sigma)),
                     p.query_aniso, p.query_angle)
                for p in pairs
            ]
            true_consts = [pair_constant(p) for p in true_pairs]
            budget = 64 * BITS_PER_PAIR
            oracle = distortion(true_consts, alloc_waterfill(true_consts, budget))
            stale = distortion(true_consts, strategy_bits(pairs, budget, "full"))
            key = distortion(true_consts, strategy_bits(pairs, budget, "key"))
            uni = distortion(true_consts, strategy_bits(pairs, budget, "uniform"))
            rs.append(stale / oracle)
            rk.append(key / oracle)
            ru.append(uni / oracle)
        print(f"{sigma:>11} {mean(rs):>11.3f} {mean(rk):>9.3f} {mean(ru):>8.3f}")


def table8_overhead():
    print("\n== 8. Codebook overhead: effective BPE vs context (32 pairs/head, "
          "DP allocation at 2.13 BPE labels) ==")
    pairs = make_pairs(32, seed=5, key_spread=1.0, query_spread=1.0)
    consts = [pair_constant(p) for p in pairs]
    curves = [[a * 2.0 ** (-b) for b in range(13)] for a in consts]
    bits = alloc_dp(curves, round(32 * BITS_PER_PAIR))
    label_bpe = sum(bits) / (2 * 32)
    print(f"label BPE {label_bpe:.3f}, bits/pair min {min(bits)} max {max(bits)}")
    print(f"{'context':>9} {'effective BPE':>14} {'overhead':>9} {'reduction vs BF16':>18}")
    for context in (128, 512, 2048, 8192, 32768, 131072):
        eff = effective_bpe(bits, context=context)
        print(f"{context:>9} {eff:>14.3f} {eff - label_bpe:>9.3f} {16.0 / eff:>17.2f}x")
    print(f"\nDEFECT reported 2.13 BPE and 7.33x vs BF16 -> implied overhead "
          f"{implied_overhead_bpe(2.13, 7.33):.3f} BPE "
          f"(label-only would be {16.0 / 2.13:.2f}x)")


if __name__ == "__main__":
    start = time.time()
    table1_heterogeneity()
    table2_bpe_sweep()
    table3_pair_vs_scalar()
    table4_empirical_codebooks()
    table5_integer_allocation()
    table6_end_to_end()
    table7_calibration_shift()
    table8_overhead()
    print(f"\n({time.time() - start:.1f}s)")
