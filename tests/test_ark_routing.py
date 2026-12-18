import math
import unittest
from dataclasses import replace

from tile_delta.ark_routing import (
    ROUTERS,
    ArkConfig,
    decode_frac_formula,
    evaluate,
    generate_stream,
    implied_retain_for_memory,
    implied_retain_for_speedup,
    layer_memory,
    linear_interference,
    memory_frac_formula,
    needle_ceiling,
    retained_indices,
    router_auc,
    run_many,
)

CFG = ArkConfig(n_tokens=800)


class TestClosedForms(unittest.TestCase):
    def test_memory_formula_limits(self):
        # Long context: memory fraction -> retained fraction.
        self.assertAlmostEqual(memory_frac_formula(0.1, 10**7, 128), 0.1,
                               places=4)
        # Short context: the fixed state dominates.
        self.assertGreater(memory_frac_formula(0.1, 256, 128), 0.3)

    def test_implied_retain_inverts_memory(self):
        for n, d in ((1600, 32), (65536, 128), (262144, 64)):
            r = implied_retain_for_memory(0.10, n, d)
            self.assertAlmostEqual(memory_frac_formula(r, n, d), 0.10)

    def test_implied_retain_for_speedup(self):
        r = implied_retain_for_speedup(3.8, 65536, 128)
        self.assertAlmostEqual(decode_frac_formula(r, 65536, 128), 1 / 3.8)
        self.assertTrue(0.25 < r < 0.27)

    def test_needle_ceiling(self):
        self.assertEqual(needle_ceiling(0.05, 0.10), 1.0)
        self.assertEqual(needle_ceiling(0.20, 0.10), 0.5)
        self.assertEqual(needle_ceiling(0.0, 0.10), 1.0)

    def test_linear_interference_scaling(self):
        self.assertAlmostEqual(linear_interference(3200, 32), 10.0)
        self.assertAlmostEqual(
            linear_interference(4 * 1600, 32) / linear_interference(1600, 32),
            2.0)

    def test_layer_memory_endpoints(self):
        per, union = layer_memory(0.1, 32, shared=1.0)
        self.assertEqual((per, union), (0.1, 0.1))   # shared need: no gap
        per, union = layer_memory(0.1, 32, shared=0.0)
        self.assertEqual(per, 0.1)
        self.assertAlmostEqual(union, 1 - 0.9**32)   # independent: union ~1
        self.assertGreater(union, 0.96)

    def test_layer_memory_monotone_in_shared(self):
        unions = [layer_memory(0.1, 16, s)[1] for s in (0, 0.25, 0.5, 1.0)]
        self.assertEqual(unions, sorted(unions, reverse=True))

    def test_router_auc(self):
        self.assertEqual(router_auc(0.0), 1.0)
        self.assertAlmostEqual(router_auc(0.5), 0.921, places=3)
        self.assertLess(router_auc(4.0), 0.58)
        self.assertGreater(router_auc(4.0), 0.5)


class TestRouters(unittest.TestCase):
    def test_budget_exact_for_all_routers(self):
        tokens, _, _ = generate_stream(CFG, 0)
        budget = round(CFG.retain_frac * CFG.n_tokens)
        for router in ROUTERS:
            keep = retained_indices(CFG, tokens, router, 0)
            if router == "full":
                self.assertEqual(len(keep), CFG.n_tokens)
            elif router == "linear":
                self.assertEqual(keep, [])
            else:
                self.assertEqual(len(keep), budget, router)
            self.assertEqual(keep, sorted(set(keep)), router)

    def test_unknown_router_raises(self):
        tokens, _, _ = generate_stream(CFG, 0)
        with self.assertRaises(ValueError):
            retained_indices(CFG, tokens, "magic", 0)

    def test_oracle_keeps_all_needles_when_budget_allows(self):
        m = evaluate(CFG, "oracle", 0)
        self.assertEqual(m.needle_retained, 1.0)

    def test_anti_keeps_no_needles(self):
        m = evaluate(CFG, "anti", 0)
        self.assertEqual(m.needle_retained, 0.0)

    def test_learned_zero_noise_is_oracle(self):
        cfg = replace(CFG, router_noise=0.0)
        tokens, _, _ = generate_stream(cfg, 1)
        self.assertEqual(retained_indices(cfg, tokens, "learned", 1),
                         retained_indices(cfg, tokens, "oracle", 1))

    def test_deterministic(self):
        self.assertEqual(evaluate(CFG, "learned", 3),
                         evaluate(CFG, "learned", 3))


class TestMechanism(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = run_many(CFG, range(3))

    def test_full_softmax_recalls_needles(self):
        self.assertGreater(self.res["full"].needle_acc, 0.98)
        self.assertEqual(self.res["full"].memory_frac, 1.0)

    def test_linear_state_loses_needles(self):
        self.assertLess(self.res["linear"].needle_acc, 0.65)
        self.assertLess(self.res["linear"].memory_frac, 0.05)

    def test_routing_beats_shrinking_at_same_budget(self):
        # Same retained fraction, same memory: oracle/novelty >> random.
        for router in ("oracle", "novelty", "learned"):
            self.assertGreater(self.res[router].needle_acc,
                               self.res["random"].needle_acc + 0.15, router)
            self.assertAlmostEqual(self.res[router].memory_frac,
                                   self.res["random"].memory_frac)

    def test_random_and_recency_barely_beat_linear(self):
        for router in ("random", "recency", "anti"):
            self.assertLess(self.res[router].needle_acc,
                            self.res["linear"].needle_acc + 0.15, router)

    def test_novelty_router_is_unsupervised_and_strong(self):
        self.assertGreater(self.res["novelty"].needle_retained, 0.7)

    def test_gated_mix_recovers_oracle_recall(self):
        gated = run_many(replace(CFG, gated=True), range(3), ("oracle",))
        self.assertGreaterEqual(gated["oracle"].needle_acc,
                                self.res["oracle"].needle_acc)
        self.assertGreater(gated["oracle"].needle_acc, 0.98)

    def test_router_noise_degrades_monotonically(self):
        accs = []
        for sigma in (0.0, 0.5, 2.0):
            m = run_many(replace(CFG, router_noise=sigma), range(3),
                         ("learned",))["learned"]
            accs.append(m.needle_acc)
        self.assertEqual(accs, sorted(accs, reverse=True))

    def test_needle_overload_saturates_oracle(self):
        # Needles at 40% with a 10% KV budget: ceiling 0.25 retained.
        cfg = replace(CFG, needle_frac=0.4)
        m = run_many(cfg, range(2), ("oracle",))["oracle"]
        self.assertAlmostEqual(m.needle_retained,
                               needle_ceiling(0.4, CFG.retain_frac),
                               delta=0.05)
        self.assertLess(m.needle_acc, 0.8)

    def test_memory_frac_matches_formula(self):
        m = self.res["oracle"]
        self.assertAlmostEqual(
            m.memory_frac,
            memory_frac_formula(CFG.retain_frac, CFG.n_tokens, CFG.dim),
            delta=0.01)


if __name__ == "__main__":
    unittest.main()
