"""Benchmarks for second-order cluster attention estimation
(RetroInferV2-style, arXiv:2612.25912).  Run from repo root:
python3 benchmarks/bench_cluster_attention.py
"""

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tile_delta.cluster_attention import (
    aggregate,
    bytes_fetched,
    estimate_first,
    estimate_second_diag,
    estimate_second_full,
    estimate_weighted,
    exact_score,
    exact_weighted,
    implied_fixed_share,
    log_ratio,
    make_cluster,
    make_query,
    retrieval_sweep,
)

SEEDS = range(30)


def ratios(sigma, shape="gaussian", rho=0.0, n=256, dim=32,
           direction=None, seeds=SEEDS):
    first, diag, full = [], [], []
    for seed in seeds:
        rng = random.Random(seed)
        c = make_cluster(rng, n, dim, sigma, shape, rho=rho)
        q = make_query(rng, dim, 1.0, direction=direction)
        ex = exact_score(c, q)
        first.append(log_ratio(estimate_first(c, q), ex))
        diag.append(log_ratio(estimate_second_diag(c, q), ex))
        full.append(log_ratio(estimate_second_full(c, q), ex))
    return aggregate(first), aggregate(diag), aggregate(full)


def table_spread():
    print("== 1. Spread sweep, Gaussian keys, d=32, n=256, |q|=1: "
          "mean log(estimate/exact) ==")
    print(f"{'sigma':>6} {'first':>8} {'second':>8} {'sd 2nd':>8}")
    for sigma in (0.25, 0.5, 1.0, 1.5, 2.0):
        (f, _), (s, sd), _ = ratios(sigma)
        print(f"{sigma:6.2f} {f:+8.3f} {s:+8.3f} {sd:8.3f}")


def table_correlation():
    print("\n== 2. Equicorrelated keys, q aligned with shared factor, "
          "sigma=0.3 ==")
    print(f"{'rho':>6} {'first':>8} {'diag':>8} {'full-cov':>9}")
    for rho in (0.0, 0.1, 0.3, 0.6, 0.9):
        (f, _), (d, _), (fu, _) = ratios(0.3, rho=rho,
                                         direction=[1.0] * 32)
        print(f"{rho:6.1f} {f:+8.3f} {d:+8.3f} {fu:+9.3f}")


def table_shape():
    print("\n== 3. Cluster shape at matched variance, concentrated "
          "q=e1, d=8, sigma=1.5, n=512 ==")
    print(f"{'shape':>10} {'first':>8} {'second':>8} {'sd 2nd':>8}")
    for shape in ("gaussian", "two_point", "uniform", "skewed"):
        (f, _), (s, sd), _ = ratios(1.5, shape=shape, n=512, dim=8,
                                    direction=[1.0] + [0.0] * 7,
                                    seeds=range(60))
        print(f"{shape:>10} {f:+8.3f} {s:+8.3f} {sd:8.3f}")
    print("   (same shapes, q spread over d=32: CLT washes shape out)")
    for shape in ("gaussian", "two_point", "uniform", "skewed"):
        (f, _), (s, sd), _ = ratios(1.5, shape=shape)
        print(f"{shape:>10} {f:+8.3f} {s:+8.3f} {sd:8.3f}")


def table_cluster_size():
    print("\n== 4. Cluster size n, Gaussian sigma=1.5: log-ratio of "
          "second order ==")
    print(f"{'n':>6} {'mean':>8} {'sd':>8}")
    for n in (16, 64, 256, 1024):
        _, (s, sd), _ = ratios(1.5, n=n, seeds=range(40))
        print(f"{n:6d} {s:+8.3f} {sd:8.3f}")


def table_value_corr():
    print("\n== 5. Value-key correlation: attention-output error, "
          "denominator-only vs value-aware correction ==")
    print(f"{'value_corr':>10} {'denom-only':>11} {'value-aware':>12}")
    for vc in (0.0, 1.0, 2.0, 4.0):
        plain, aware = [], []
        for seed in SEEDS:
            rng = random.Random(seed)
            c = make_cluster(rng, 256, 32, 1.0, value_corr=vc)
            q = make_query(rng, 32, 1.0, direction=[1.0] * 32)
            exact_out = exact_weighted(c, q) / exact_score(c, q)
            den = estimate_second_diag(c, q)
            plain.append(abs(estimate_weighted(c, q) / den - exact_out))
            aware.append(abs(estimate_weighted(c, q, True) / den
                             - exact_out))
        print(f"{vc:10.1f} {aggregate(plain)[0]:11.3f} "
              f"{aggregate(aware)[0]:12.3f}")


def table_retrieval():
    print("\n== 6. Retrieval hybrid: 64 clusters x 128 tokens, mixed "
          "spread, fetch top clusters by estimated score ==")
    print(f"{'order':>7} {'fetched':>8} {'output err':>11} "
          f"{'score log err':>14}")
    for order in ("first", "second"):
        rows = {}
        for seed in range(100, 112):
            rng = random.Random(seed)
            clusters = []
            for _ in range(64):
                centre = [rng.gauss(0, 0.7) for _ in range(32)]
                sigma = rng.choice([0.3, 0.6, 1.0, 1.5])
                clusters.append(make_cluster(rng, 128, 32, sigma,
                                             centre=centre,
                                             value_corr=1.0))
            q = make_query(rng, 32, 1.0)
            for row in retrieval_sweep(clusters, q,
                                       [0.0, 0.125, 0.25, 0.5], order):
                rows.setdefault(row.fetched_fraction, []).append(row)
        for frac in sorted(rows):
            rs = rows[frac]
            print(f"{order:>7} {frac:8.3f} "
                  f"{aggregate([r.output_error for r in rs])[0]:11.4f} "
                  f"{aggregate([r.score_log_error for r in rs])[0]:+14.3f}")


def table_query_norm():
    print("\n== 7. Query norm (temperature): Gaussian sigma=1, d=32 ==")
    print(f"{'|q|':>6} {'first':>8} {'second':>8} {'sd 2nd':>8}")
    for norm in (0.5, 1.0, 1.5, 2.0):
        first, diag = [], []
        for seed in SEEDS:
            rng = random.Random(seed)
            c = make_cluster(rng, 256, 32, 1.0)
            q = make_query(rng, 32, norm)
            ex = exact_score(c, q)
            first.append(log_ratio(estimate_first(c, q), ex))
            diag.append(log_ratio(estimate_second_diag(c, q), ex))
        (f, _), (s, sd) = aggregate(first), aggregate(diag)
        print(f"{norm:6.1f} {f:+8.3f} {s:+8.3f} {sd:8.3f}")


def table_cost():
    print("\n== 8. Byte cost (8192 tokens, d=128, 64 clusters, fp16) "
          "and inverting the reported 81.7% latency cut ==")
    full = 8192 * 256 * 2
    for frac in (0.0, 0.125, 0.25, 0.5, 1.0):
        b = bytes_fetched(8192, 128, 64, frac)
        print(f"fetched {frac:5.3f}: {b:>9,} bytes "
              f"({b / full:.3f} of full KV)")
    speedup = 1.0 / (1.0 - 0.817)
    print(f"latency cut 81.7% = {speedup:.2f}x; implied fixed share "
          f"if fetched fraction is:")
    for frac in (0.05, 0.10, 0.15):
        print(f"  fetched {frac:.2f} -> fixed "
              f"{implied_fixed_share(speedup, frac):.3f}")


if __name__ == "__main__":
    start = time.time()
    table_spread()
    table_correlation()
    table_shape()
    table_cluster_size()
    table_value_corr()
    table_retrieval()
    table_query_norm()
    table_cost()
    print(f"\n({time.time() - start:.1f}s)")
