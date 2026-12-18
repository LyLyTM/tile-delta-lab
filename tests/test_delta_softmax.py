import math
import unittest
from dataclasses import replace

from tile_delta.delta_softmax import (
    STRATEGIES,
    StreamConfig,
    capacity_writes,
    entry_survivals,
    evaluate,
    false_erasure_rate,
    generate_stream,
    hinge,
    implied_live_frac,
    implied_overwritten_frac,
    marginal_bytes_per_token,
    overwrites_to_kill,
    run_many,
    survival_after,
)

CFG = StreamConfig(n_tokens=2000)


class TestClosedForms(unittest.TestCase):
    def test_orthogonal_exactly_zero_decay(self):
        self.assertEqual(hinge(0.0, 0.9), 0.0)
        self.assertEqual(survival_after(0.0, 0.9, 20.0, 10**6), 1.0)
        self.assertEqual(overwrites_to_kill(0.0, 0.9, 20.0), math.inf)
        self.assertEqual(overwrites_to_kill(0.9, 0.9, 20.0), math.inf)

    def test_same_key_survival_geometric(self):
        s1 = survival_after(1.0, 0.9, 20.0, 1)
        self.assertAlmostEqual(s1, math.exp(-2.0))
        self.assertAlmostEqual(survival_after(1.0, 0.9, 20.0, 3), s1**3)
        m = overwrites_to_kill(1.0, 0.9, 20.0)
        self.assertLess(survival_after(1.0, 0.9, 20.0, math.ceil(m)), 0.01)

    def test_twin_kills_slower_than_same_key(self):
        self.assertGreater(overwrites_to_kill(0.94, 0.9, 20.0),
                           overwrites_to_kill(1.0, 0.9, 20.0))
        # tau above the twin cosine protects the twin completely.
        self.assertEqual(overwrites_to_kill(0.94, 0.95, 20.0), math.inf)

    def test_false_erasure_falls_with_dim_and_tau(self):
        self.assertGreater(false_erasure_rate(8, 0.9, 20.0),
                           false_erasure_rate(64, 0.9, 20.0))
        self.assertGreater(false_erasure_rate(32, 0.5, 20.0),
                           false_erasure_rate(32, 0.9, 20.0))
        self.assertGreater(capacity_writes(64, 0.9, 20.0),
                           capacity_writes(8, 0.9, 20.0))

    def test_capacity_scales_inverse_kappa(self):
        a = capacity_writes(16, 0.7, 10.0)
        b = capacity_writes(16, 0.7, 20.0)
        self.assertAlmostEqual(a / b, 2.0, places=6)

    def test_inversion(self):
        self.assertAlmostEqual(implied_live_frac(12.0), 1 / 12)
        # Filler above the live fraction makes the shrink impossible.
        self.assertEqual(implied_overwritten_frac(12.0, 0.35), math.inf)
        self.assertAlmostEqual(implied_overwritten_frac(12.0, 0.0), 11 / 12)
        self.assertAlmostEqual(marginal_bytes_per_token(0.0, 8192.0), 0.0)


class TestStream(unittest.TestCase):
    def test_stream_shape_and_twin_cos(self):
        stream = generate_stream(CFG, 0)
        self.assertEqual(len(stream.entries), CFG.n_tokens)
        self.assertEqual(len(stream.persistent), CFG.n_persistent)
        # First twin pair has cosine exactly twin_cos.
        self.assertAlmostEqual(stream.cos[0][1], CFG.twin_cos, places=9)
        kinds = {e.kind for e in stream.entries}
        self.assertEqual(kinds, {"persistent", "state", "draft", "filler"})

    def test_deterministic_per_seed(self):
        a = generate_stream(CFG, 3)
        b = generate_stream(CFG, 3)
        self.assertEqual([e.entity for e in a.entries],
                         [e.entity for e in b.entries])

    def test_clustered_preserves_multiset(self):
        a = generate_stream(CFG, 1)
        b = generate_stream(CFG, 1, clustered=True)
        self.assertEqual(sorted((e.entity, e.value) for e in a.entries),
                         sorted((e.entity, e.value) for e in b.entries))
        kinds = [e.kind for e in b.entries]
        self.assertEqual(kinds, sorted(kinds, key={
            "persistent": 0, "filler": 1, "draft": 2, "state": 3}.get))

    def test_survival_bounds_and_latest(self):
        stream = generate_stream(CFG, 2)
        surv = entry_survivals(stream, 0.9, 20.0)
        self.assertTrue(all(0.0 < s <= 1.0 for s in surv))
        # The very last entry has no later writes: survival exactly 1.
        self.assertEqual(surv[-1], 1.0)


class TestStrategies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = run_many(CFG, range(4))

    def test_all_strategies_present(self):
        self.assertEqual(set(self.res), set(STRATEGIES))

    def test_oracle_perfect_and_smallest(self):
        o = self.res["oracle"]
        self.assertEqual(o.persistent_recall, 1.0)
        self.assertEqual(o.latest_accuracy, 1.0)
        self.assertEqual(o.stale_mass, 0.0)
        self.assertLess(o.live_frac, 0.1)

    def test_append_stale_mass_high(self):
        a = self.res["append"]
        self.assertEqual(a.live_frac, 1.0)
        self.assertGreater(a.stale_mass, 0.3)
        self.assertLess(a.latest_accuracy, self.res["delta_token"].latest_accuracy)

    def test_delta_beats_age_decay_on_latest(self):
        self.assertGreater(self.res["delta_token"].latest_accuracy,
                           self.res["age_decay"].latest_accuracy)
        self.assertLess(self.res["delta_token"].stale_mass,
                        self.res["age_decay"].stale_mass)

    def test_page_never_frees_less_than_token(self):
        self.assertGreaterEqual(self.res["delta_page"].live_frac,
                                self.res["delta_token"].live_frac)

    def test_clustered_pages_free_more(self):
        inter = run_many(CFG, range(4), page=16)["delta_page"].live_frac
        clust = run_many(CFG, range(4), clustered=True,
                         page=16)["delta_page"].live_frac
        self.assertLess(clust, inter - 0.2)

    def test_filler_floor(self):
        # Novel filler is never overwritten: live fraction has a floor.
        cfg = replace(CFG, filler_frac=0.9)
        live = run_many(cfg, range(3))["delta_token"].live_frac
        self.assertGreater(live, 0.85)

    def test_low_tau_collateral_damage(self):
        # tau below the twin cosine lets overwrites erase persistent twins.
        hi = run_many(CFG, range(4), tau=0.95)["delta_token"]
        lo = run_many(CFG, range(4), tau=0.5)["delta_token"]
        self.assertLess(lo.persistent_survival, hi.persistent_survival)

    def test_unknown_strategy_raises(self):
        stream = generate_stream(CFG, 0)
        with self.assertRaises(ValueError):
            evaluate(stream, CFG, "nope")


if __name__ == "__main__":
    unittest.main()
