import unittest

from tile_delta.tool_kv import (
    compare_policies,
    exposed_restore,
    implied_exposed_share,
    make_jobs,
    simulate,
)


def avg(make, policy, seeds=range(5), **kw):
    ms = [simulate(make(s), policy=policy, **kw) for s in seeds]
    return {k: sum(getattr(m, k) for m in ms) / len(ms)
            for k in ("mean_serving", "mean_queue", "mean_exposed_restore",
                      "mem_occupancy", "idle_prefetch", "evictions")}


class TestToolKV(unittest.TestCase):
    def test_exposed_restore_serial_vs_layerwise(self):
        self.assertEqual(exposed_restore(2.0, 0.5, overlapped=False), 2.0)
        self.assertEqual(exposed_restore(2.0, 0.5, overlapped=True), 1.5)
        self.assertEqual(exposed_restore(0.4, 0.5, overlapped=True), 0.0)
        self.assertEqual(exposed_restore(0.0, 0.5, overlapped=True), 0.0)

    def test_implied_share_inversion(self):
        self.assertAlmostEqual(implied_exposed_share(0.341), 0.341)
        self.assertAlmostEqual(implied_exposed_share(0.479, 0.8), 0.599, places=3)
        with self.assertRaises(ValueError):
            implied_exposed_share(0.4, 0.0)

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            simulate(make_jobs(n_jobs=2), policy="magic")

    def test_all_jobs_complete_and_occupancy_bounded(self):
        for policy in ("retain", "offload", "forecast", "forecast_update", "oracle"):
            m = simulate(make_jobs(seed=3), policy=policy)
            self.assertGreater(m.throughput, 0.0, policy)
            self.assertGreater(m.mean_job_latency, 0.0, policy)
            self.assertLessEqual(m.mem_occupancy, 1.0, policy)

    def test_retain_deadlock_free_under_tiny_memory(self):
        # Cap fits barely two KVs: eviction must keep the system live.
        m = simulate(make_jobs(n_jobs=40, seed=1), policy="retain",
                     memory_cap=24.0)
        self.assertGreater(m.throughput, 0.0)
        self.assertGreater(m.evictions, 0.0)

    def test_forecast_beats_offload_at_default_load(self):
        f = avg(lambda s: make_jobs(seed=s), "forecast")["mean_serving"]
        o = avg(lambda s: make_jobs(seed=s), "offload")["mean_serving"]
        self.assertLess(f, 0.8 * o)

    def test_retain_wins_when_memory_abundant(self):
        r = avg(lambda s: make_jobs(seed=s), "retain",
                memory_cap=10000.0)["mean_serving"]
        f = avg(lambda s: make_jobs(seed=s), "forecast",
                memory_cap=10000.0)["mean_serving"]
        self.assertLess(r, f)

    def test_retain_collapses_under_memory_pressure(self):
        r = avg(lambda s: make_jobs(seed=s), "retain",
                memory_cap=120.0)["mean_serving"]
        f = avg(lambda s: make_jobs(seed=s), "forecast",
                memory_cap=120.0)["mean_serving"]
        self.assertGreater(r, 1.5 * f)

    def test_oracle_bounds_forecast(self):
        oracle = avg(lambda s: make_jobs(seed=s), "oracle")["mean_serving"]
        f = avg(lambda s: make_jobs(seed=s), "forecast")["mean_serving"]
        self.assertLess(oracle, f)

    def test_zero_forecast_error_matches_oracle(self):
        f = avg(lambda s: make_jobs(forecast_sigma=0.0, seed=s),
                "forecast")["mean_serving"]
        oracle = avg(lambda s: make_jobs(forecast_sigma=0.0, seed=s),
                     "oracle")["mean_serving"]
        self.assertAlmostEqual(f, oracle, delta=0.05)

    def test_forecast_error_costs_and_idles_memory(self):
        lo = avg(lambda s: make_jobs(forecast_sigma=0.0, seed=s), "forecast")
        hi = avg(lambda s: make_jobs(forecast_sigma=1.0, seed=s), "forecast")
        self.assertGreater(hi["mean_serving"], lo["mean_serving"])
        self.assertGreater(hi["idle_prefetch"], lo["idle_prefetch"])
        self.assertEqual(lo["idle_prefetch"], 0.0)

    def test_forecast_update_helps(self):
        f = avg(lambda s: make_jobs(seed=s), "forecast")
        u = avg(lambda s: make_jobs(seed=s), "forecast_update")
        self.assertLess(u["mean_serving"], f["mean_serving"])
        self.assertLess(u["idle_prefetch"], f["idle_prefetch"])

    def test_bulk_fraction_zero_is_layerwise_only(self):
        z = avg(lambda s: make_jobs(seed=s), "forecast", bulk_frac=0.0)
        b = avg(lambda s: make_jobs(seed=s), "forecast", bulk_frac=0.7)
        self.assertEqual(z["idle_prefetch"], 0.0)
        self.assertGreater(z["mean_exposed_restore"],
                           b["mean_exposed_restore"])
        self.assertGreater(z["mean_serving"], b["mean_serving"])

    def test_longer_suffix_hides_more_restore(self):
        short = avg(lambda s: make_jobs(suffix_mean=0.05, seed=s), "forecast")
        long = avg(lambda s: make_jobs(suffix_mean=1.0, seed=s), "forecast")
        self.assertLess(long["mean_exposed_restore"],
                        short["mean_exposed_restore"])

    def test_faster_bandwidth_shrinks_policy_gap(self):
        def gap(bw):
            o = avg(lambda s: make_jobs(seed=s), "offload",
                    bandwidth=bw)["mean_serving"]
            f = avg(lambda s: make_jobs(seed=s), "forecast",
                    bandwidth=bw)["mean_serving"]
            return o - f
        self.assertGreater(gap(4.0), gap(24.0))

    def test_higher_arrival_rate_widens_forecast_advantage(self):
        def saving(rate):
            o = avg(lambda s: make_jobs(arrival_rate=rate, seed=s),
                    "offload")["mean_serving"]
            f = avg(lambda s: make_jobs(arrival_rate=rate, seed=s),
                    "forecast")["mean_serving"]
            return (o - f) / o
        self.assertGreater(saving(1.0), saving(0.4))

    def test_compare_policies_covers_all(self):
        results = compare_policies(make_jobs(n_jobs=30, seed=2))
        self.assertEqual(set(results),
                         {"retain", "offload", "forecast",
                          "forecast_update", "oracle"})

    def test_deterministic_same_seed(self):
        a = simulate(make_jobs(seed=9), policy="forecast")
        b = simulate(make_jobs(seed=9), policy="forecast")
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
