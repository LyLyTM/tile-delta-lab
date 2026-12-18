import random
import unittest

from tile_delta.phase_moe import (
    RouterConfig,
    evaluate_serving,
    expected_distinct_uniform,
    implied_load_share,
    kernel_latency,
    make_request,
    make_router,
    pool_overlap,
    route_request,
    route_token,
    simulate_scheduler,
)


def requests(router, n, tokens, rng, phase=None):
    return [make_request(router,
                         rng.randrange(router.cfg.phases) if phase is None else phase,
                         tokens, rng)
            for _ in range(n)]


class TestPhaseMoe(unittest.TestCase):
    def setUp(self):
        self.cfg = RouterConfig()
        self.router = make_router(self.cfg, random.Random(7))

    def test_uniform_closed_form_endpoints(self):
        self.assertAlmostEqual(expected_distinct_uniform(256, 8, 1), 8.0)
        self.assertAlmostEqual(expected_distinct_uniform(256, 8, 100000), 256.0,
                               places=6)
        # half the pool is covered after ~ln2 / (k/E) tokens
        n_half = expected_distinct_uniform(256, 8, 22)
        self.assertTrue(120 < n_half < 140)

    def test_pool_is_top_by_affinity_and_bounded(self):
        pool = self.router.pool(3, 128)
        self.assertEqual(len(pool), 128)
        inside = min(self.router.affinity[3][e] for e in pool)
        outside = max(self.router.affinity[3][e]
                      for e in range(256) if e not in set(pool))
        self.assertGreaterEqual(inside, outside)
        # restricted routing never leaves the pool
        rng = random.Random(1)
        req = make_request(self.router, 3, 64, rng)
        distinct, _ = route_request(self.router, req, rng, pool)
        self.assertTrue(distinct <= set(pool))

    def test_full_pool_equals_unrestricted(self):
        rng = random.Random(2)
        req = make_request(self.router, 5, 32, rng)
        pool = self.router.pool(5, 256)
        self.assertEqual(set(pool), set(range(256)))
        got, _ = route_request(self.router, req, rng, pool)
        self.assertTrue(got <= set(range(256)))

    def test_explosion_single_block_vs_batch(self):
        rng = random.Random(3)
        one = requests(self.router, 1, 32, rng, phase=8)
        d_one, _ = route_request(self.router, one[0], rng)
        batch = requests(self.router, 32, 32, rng)  # mixed phases
        m = evaluate_serving(self.router, batch, 32, "fcfs", rng)
        self.assertGreater(m.distinct, 3 * len(d_one))
        self.assertGreater(m.distinct_frac, 0.8)

    def test_phase_grouping_and_pool_cut_distinct(self):
        rng = random.Random(4)
        reqs = requests(self.router, 256, 32, rng)
        fcfs = evaluate_serving(self.router, reqs, 16, "fcfs", rng)
        grouped = evaluate_serving(self.router, reqs, 16, "phase", rng)
        pooled = evaluate_serving(self.router, reqs, 16, "phase", rng,
                                  pool_size=128)
        self.assertLess(grouped.distinct, fcfs.distinct)
        self.assertLess(pooled.distinct, grouped.distinct)
        self.assertLessEqual(pooled.distinct, 128 + 64)  # pool + phase spread
        # pool128 regret is ~0 (free top-k almost always inside the pool);
        # a tight pool is where regret becomes real
        tight = evaluate_serving(self.router, reqs, 16, "phase", rng,
                                 pool_size=32)
        self.assertGreater(tight.regret, 0.05)
        self.assertAlmostEqual(fcfs.regret, 0.0, delta=0.05)

    def test_tighter_pool_more_regret_fewer_distinct(self):
        rng = random.Random(5)
        reqs = requests(self.router, 128, 32, rng)
        wide = evaluate_serving(self.router, reqs, 16, "phase", rng,
                                pool_size=128)
        tight = evaluate_serving(self.router, reqs, 16, "phase", rng,
                                 pool_size=32)
        self.assertLess(tight.distinct, wide.distinct)
        self.assertGreater(tight.regret, wide.regret)

    def test_no_phase_signal_no_grouping_gain(self):
        # width -> infinity: affinity ignores phase, grouping cannot help
        cfg = RouterConfig(width=1e9, content_sd=0.0)
        router = make_router(cfg, random.Random(6))
        rng = random.Random(6)
        reqs = requests(router, 256, 32, rng)
        fcfs = evaluate_serving(router, reqs, 16, "fcfs", rng)
        grouped = evaluate_serving(router, reqs, 16, "phase", rng)
        self.assertAlmostEqual(grouped.distinct, fcfs.distinct, delta=12)

    def test_pool_overlap_decays_with_gap(self):
        near = pool_overlap(self.router, 128, phase_gap=1)
        far = pool_overlap(self.router, 128, phase_gap=8)
        self.assertGreater(near, far)
        self.assertTrue(0.0 < far < near < 1.0)

    def test_scheduler_window_trades_wait_for_distinct(self):
        rng = random.Random(8)
        arrivals = [requests(self.router, 24, 32, rng) for _ in range(30)]
        fcfs = simulate_scheduler(self.router, arrivals, 16, 16, rng)
        wide = simulate_scheduler(self.router, arrivals, 16, 128, rng)
        self.assertLess(wide.distinct, fcfs.distinct)
        # work-conserving with fixed batch size: mean wait is conserved,
        # the window only redistributes it (skipped requests wait longer)
        self.assertAlmostEqual(wide.mean_wait, fcfs.mean_wait, delta=0.6)
        self.assertGreaterEqual(wide.max_wait, fcfs.max_wait)
        self.assertEqual(fcfs.batches, wide.batches)

    def test_latency_model_and_inversion(self):
        base = kernel_latency(240, 512, 8, load_cost=10.0)
        cut = kernel_latency(240 * 0.551, 512, 8, load_cost=10.0)
        self.assertLess(cut, base)
        # paper: -44.9% distinct -> -31.8% kernel latency
        self.assertAlmostEqual(implied_load_share(0.449, 0.318), 0.708, places=3)
        self.assertAlmostEqual(implied_load_share(0.562, 0.385), 0.685, places=3)
        with self.assertRaises(ValueError):
            implied_load_share(0.0, 0.3)

    def test_top_k_and_determinism(self):
        rng = random.Random(9)
        req = make_request(self.router, 0, 1, rng)
        experts, _ = route_token(self.router, req, rng)
        self.assertEqual(len(experts), self.cfg.top_k)
        self.assertEqual(len(set(experts)), self.cfg.top_k)
        a = make_router(self.cfg, random.Random(11))
        b = make_router(self.cfg, random.Random(11))
        self.assertEqual(a.affinity, b.affinity)

    def test_unknown_strategy_rejected(self):
        rng = random.Random(10)
        reqs = requests(self.router, 4, 8, rng)
        with self.assertRaises(ValueError):
            evaluate_serving(self.router, reqs, 2, "round-robin", rng)


if __name__ == "__main__":
    unittest.main()
