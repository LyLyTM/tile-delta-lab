"""Benchmark: forecast-overlap KV restore (ToolKV-style), 8 tables.

Every cell averages 5 seeds x 240 jobs on identical streams per policy.
Defaults: 6 turns/job, decode ~1.0, suffix prefill ~0.35, KV 6 -> 10
units, tool wait lognormal median 6, forecast sigma 0.5, memory cap
160, 16 compute slots, restore bandwidth 6 units/time.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tile_delta.tool_kv import implied_exposed_share, make_jobs, simulate

POLICIES = ("retain", "offload", "forecast", "forecast_update", "oracle")


def avg(make, policy, **kw):
    ms = [simulate(make(s), policy=policy, **kw) for s in range(5)]
    keys = ("mean_serving", "p95_serving", "mean_queue",
            "mean_exposed_restore", "mem_occupancy", "idle_prefetch",
            "evictions", "throughput")
    return {k: sum(getattr(m, k) for m in ms) / len(ms) for k in keys}


def table(title, header, rows):
    print(f"\n== {title} ==")
    print(" | ".join(header))
    for row in rows:
        print(" | ".join(str(c) for c in row))


def main():
    # 1. Arrival rate: the paper's headline axis.
    rows = []
    for rate in (0.4, 0.7, 1.0, 1.4):
        vals = {p: avg(lambda s, r=rate: make_jobs(arrival_rate=r, seed=s), p)
                for p in POLICIES}
        saving = 1 - vals["forecast"]["mean_serving"] / vals["offload"]["mean_serving"]
        rows.append([rate] + [f"{vals[p]['mean_serving']:.3f}" for p in POLICIES]
                    + [f"{saving:.1%}"])
    table("1. mean serving time vs arrival rate",
          ["rate", *POLICIES, "forecast saving vs offload"], rows)

    # 2. Forecast error.
    rows = []
    for sigma in (0.0, 0.25, 0.5, 1.0, 1.5):
        f = avg(lambda s, g=sigma: make_jobs(forecast_sigma=g, seed=s), "forecast")
        u = avg(lambda s, g=sigma: make_jobs(forecast_sigma=g, seed=s),
                "forecast_update")
        rows.append([sigma, f"{f['mean_serving']:.3f}", f"{u['mean_serving']:.3f}",
                     f"{f['idle_prefetch']:.1f}", f"{u['idle_prefetch']:.1f}",
                     f"{f['mean_exposed_restore']:.3f}"])
    table("2. forecast error sigma",
          ["sigma", "forecast", "forecast_update", "idle mem-time/job",
           "idle (update)", "exposed restore"], rows)

    # 3. Suffix length: layerwise overlap capacity.
    rows = []
    for suffix in (0.05, 0.35, 1.0, 2.0):
        o = avg(lambda s, x=suffix: make_jobs(suffix_mean=x, seed=s), "offload")
        f = avg(lambda s, x=suffix: make_jobs(suffix_mean=x, seed=s), "forecast")
        rows.append([suffix, f"{o['mean_serving']:.3f}",
                     f"{f['mean_serving']:.3f}",
                     f"{f['mean_exposed_restore']:.3f}",
                     f"{o['mean_exposed_restore']:.3f}"])
    table("3. suffix prefill length (overlap window)",
          ["suffix", "offload", "forecast", "exposed (forecast)",
           "exposed (offload)"], rows)

    # 4. Bulk fraction.
    rows = []
    for bf in (0.0, 0.3, 0.5, 0.7, 0.9, 1.0):
        f = avg(lambda s: make_jobs(seed=s), "forecast", bulk_frac=bf)
        rows.append([bf, f"{f['mean_serving']:.3f}",
                     f"{f['mem_occupancy']:.3f}", f"{f['idle_prefetch']:.1f}",
                     f"{f['evictions']:.2f}"])
    table("4. bulk prefetch fraction",
          ["bulk_frac", "forecast", "mem occupancy", "idle mem-time/job",
           "evictions/job"], rows)

    # 5. Memory cap.
    rows = []
    for cap in (80, 120, 160, 240, 10000):
        vals = {p: avg(lambda s: make_jobs(seed=s), p, memory_cap=float(cap))
                for p in ("retain", "offload", "forecast", "oracle")}
        rows.append([cap] + [f"{vals[p]['mean_serving']:.3f}"
                             for p in ("retain", "offload", "forecast", "oracle")]
                    + [f"{vals['retain']['evictions']:.2f}"])
    table("5. GPU memory cap",
          ["cap", "retain", "offload", "forecast", "oracle",
           "retain evictions/job"], rows)

    # 6. Tool wait length.
    rows = []
    for median in (1, 3, 6, 12, 24):
        vals = {p: avg(lambda s, x=median: make_jobs(tool_median=float(x), seed=s), p)
                for p in ("retain", "offload", "forecast")}
        rows.append([median] + [f"{vals[p]['mean_serving']:.3f}"
                                for p in ("retain", "offload", "forecast")])
    table("6. tool wait median",
          ["median", "retain", "offload", "forecast"], rows)

    # 7. Restore bandwidth.
    rows = []
    for bw in (2, 4, 6, 12, 24):
        o = avg(lambda s: make_jobs(seed=s), "offload", bandwidth=float(bw))
        f = avg(lambda s: make_jobs(seed=s), "forecast", bandwidth=float(bw))
        rows.append([bw, f"{o['mean_serving']:.3f}", f"{f['mean_serving']:.3f}",
                     f"{1 - f['mean_serving'] / o['mean_serving']:.1%}"])
    table("7. restore bandwidth",
          ["bandwidth", "offload", "forecast", "saving"], rows)

    # 8. Inversion of the published 34.1-47.9% reduction.
    rows = []
    for reduction in (0.341, 0.479):
        rows.append([f"{reduction:.1%}"]
                    + [f"{implied_exposed_share(reduction, e):.1%}"
                       for e in (1.0, 0.8, 0.6)])
    table("8. implied exposed restore+queue share of baseline serving time",
          ["published reduction", "eliminates 100%", "eliminates 80%",
           "eliminates 60%"], rows)


if __name__ == "__main__":
    main()
