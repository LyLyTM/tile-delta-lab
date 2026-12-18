import math
import unittest

from tile_delta.reanchor import (
    Field,
    FieldConfig,
    aggregate,
    implied_fixed_fraction,
    predict,
    reference_trajectory,
    run_many,
    run_strategy,
    spearman,
)

SEEDS = range(8)


def make(seed=0, **kw):
    fld = Field(FieldConfig(seed=seed), **kw)
    return fld, reference_trajectory(fld)


class TestPredict(unittest.TestCase):
    def test_hold_returns_last_anchor(self):
        anchors = [(0, [1.0, 2.0]), (4, [3.0, 4.0])]
        self.assertEqual(predict(anchors, 7, 0), [3.0, 4.0])

    def test_linear_extrapolation_exact_on_line(self):
        anchors = [(0, [0.0]), (2, [2.0])]
        self.assertAlmostEqual(predict(anchors, 5, 1)[0], 5.0)

    def test_quadratic_exact_on_parabola(self):
        anchors = [(t, [float(t * t)]) for t in (0, 2, 4)]
        self.assertAlmostEqual(predict(anchors, 6, 2)[0], 36.0)

    def test_order_falls_back_without_history(self):
        self.assertEqual(predict([(3, [1.0])], 9, 2), [1.0])

    def test_no_anchors_raises(self):
        with self.assertRaises(ValueError):
            predict([], 0, 1)


class TestStrategies(unittest.TestCase):
    def test_full_evaluation_is_reference(self):
        fld, ref = make()
        r = run_strategy(fld, ref, mode="full")
        self.assertEqual(r.evals, fld.cfg.steps)
        self.assertEqual(r.final_error, 0.0)
        self.assertEqual(r.max_deviation, 0.0)

    def test_fixed_interval_eval_count(self):
        fld, ref = make()
        r = run_strategy(fld, ref, mode="fixed", interval=4)
        self.assertEqual(r.evals, fld.cfg.steps // 4)

    def test_adaptive_spends_more_when_tau_shrinks(self):
        loose = run_many(SEEDS, mode="adaptive", tau=1.0)
        tight = run_many(SEEDS, mode="adaptive", tau=0.1)
        self.assertGreater(tight["evals"], loose["evals"])
        self.assertLess(tight["mean_reuse_error"], loose["mean_reuse_error"])

    def test_adaptive_beats_fixed_tail_at_matched_budget(self):
        fixed = run_many(SEEDS, mode="fixed", interval=8)
        adapt = run_many(SEEDS, mode="adaptive", tau=1.6)
        self.assertLess(adapt["max_reuse_error"], fixed["max_reuse_error"])
        self.assertLess(adapt["mean_reuse_error"], fixed["mean_reuse_error"])

    def test_calibration_recovers_from_wrong_scale(self):
        frozen = run_many(SEEDS, mode="adaptive", tau=0.35,
                          calibrate=False, initial_scale=0.05)
        calib = run_many(SEEDS, mode="adaptive", tau=0.35,
                         calibrate=True, initial_scale=0.05)
        self.assertLess(calib["mean_reuse_error"],
                        frozen["mean_reuse_error"] / 4)

    def test_frozen_huge_scale_never_skips(self):
        fld, ref = make()
        r = run_strategy(fld, ref, mode="adaptive", tau=0.35,
                         calibrate=False, initial_scale=1e6)
        self.assertEqual(r.evals, fld.cfg.steps)

    def test_regime_shift_adaptive_self_adjusts(self):
        fixed = run_many(SEEDS, speed_shift_at=0.5, speed_shift_factor=3.0,
                         mode="fixed", interval=4)
        adapt = run_many(SEEDS, speed_shift_at=0.5, speed_shift_factor=3.0,
                         mode="adaptive", tau=0.35)
        self.assertGreater(adapt["evals"], fixed["evals"])
        self.assertLess(adapt["mean_reuse_error"],
                        fixed["mean_reuse_error"] / 4)

    def test_unknown_mode_and_signal_raise(self):
        fld, ref = make()
        with self.assertRaises(ValueError):
            run_strategy(fld, ref, mode="nope")
        with self.assertRaises(ValueError):
            run_strategy(fld, ref, mode="adaptive", signal="nope")


class TestSignals(unittest.TestCase):
    def test_age_is_weak_routing_signal(self):
        logs = []
        for seed in SEEDS:
            fld, ref = make(seed)
            logs += run_strategy(fld, ref, mode="fixed",
                                 interval=8).signal_log
        errs = [e for _, e in logs]
        rho_age = spearman([d["age"] for d, _ in logs], errs)
        rho_exp = spearman([d["exposure"] for d, _ in logs], errs)
        self.assertLess(rho_age, 0.6)
        self.assertGreater(rho_exp, rho_age + 0.2)

    def test_spearman_perfect_and_reversed(self):
        xs = [1.0, 2.0, 3.0, 4.0]
        self.assertAlmostEqual(spearman(xs, xs), 1.0)
        self.assertAlmostEqual(spearman(xs, xs[::-1]), -1.0)

    def test_spearman_ties(self):
        self.assertAlmostEqual(
            spearman([1.0, 1.0, 2.0, 3.0], [1.0, 1.0, 2.0, 3.0]), 1.0)


class TestAnalysis(unittest.TestCase):
    def test_implied_fixed_fraction(self):
        # speedup 2x while evaluating 25% -> fixed share = (0.5-0.25)/0.75
        self.assertAlmostEqual(implied_fixed_fraction(2.0, 0.25), 1 / 3)
        with self.assertRaises(ValueError):
            implied_fixed_fraction(2.0, 1.0)

    def test_aggregate_means(self):
        fld, ref = make()
        r = run_strategy(fld, ref, mode="fixed", interval=4)
        agg = aggregate([r, r])
        self.assertEqual(agg["evals"], r.evals)
        self.assertTrue(math.isfinite(agg["final_error"]))


if __name__ == "__main__":
    unittest.main()
