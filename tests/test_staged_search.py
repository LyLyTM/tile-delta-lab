import random
import unittest

from tile_delta.staged_search import (
    SearchConfig,
    beam_search,
    beam_tokens,
    best_of_n,
    bon_tokens,
    evaluate,
    expected_single_accuracy,
    scoring_share,
    sigmoid,
    staged_search,
    staged_tokens,
    true_prefix_value,
    with_cfg,
)

CFG = SearchConfig()


def acc(strategy, cfg=CFG, problems=800, seed=0):
    return evaluate(lambda rng: strategy(rng, cfg), problems, seed)


class TestModel(unittest.TestCase):
    def test_sigmoid_midpoint(self):
        self.assertAlmostEqual(sigmoid(0.0), 0.5)

    def test_single_accuracy_matches_simulation(self):
        analytic = expected_single_accuracy(CFG)
        simulated = acc(lambda r, c: best_of_n(r, c, 1), problems=4000)
        self.assertAlmostEqual(analytic, simulated["accuracy"], delta=0.03)
        self.assertTrue(0.3 < analytic < 0.45)

    def test_true_prefix_value_monotonic_in_quality(self):
        values = [true_prefix_value(q, 2, CFG) for q in (-2, -1, 0, 1, 2)]
        self.assertEqual(values, sorted(values))

    def test_true_prefix_value_sharpens_with_stage(self):
        early = true_prefix_value(2.0, 1, CFG)
        late = true_prefix_value(2.0, CFG.stages, CFG)
        self.assertGreater(late, early)
        self.assertAlmostEqual(
            true_prefix_value(0.0, CFG.stages, CFG),
            sigmoid(CFG.bias), places=6)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            SearchConfig(stages=0)
        with self.assertRaises(ValueError):
            SearchConfig(signal_corr=1.5)
        with self.assertRaises(ValueError):
            SearchConfig(persistence=1.0)


class TestBudgets(unittest.TestCase):
    def test_token_formulas(self):
        self.assertEqual(bon_tokens(CFG, 16), 64)
        self.assertEqual(beam_tokens(CFG, 4, 4), 52)
        self.assertEqual(staged_tokens(CFG, 4, 2), 64)
        self.assertEqual(staged_tokens(with_cfg(CFG, stages=1), 16, 1), 16)

    def test_scoring_dominates_staged_budget(self):
        self.assertAlmostEqual(scoring_share(CFG, 4, 2), 0.75)
        self.assertGreater(scoring_share(CFG, 2, 8),
                           scoring_share(CFG, 8, 1))

    def test_result_tokens_match_formulas(self):
        rng = random.Random(1)
        self.assertEqual(staged_search(rng, CFG, 4, 2).tokens, 64)
        self.assertEqual(beam_search(rng, CFG, 4, 4).tokens, 52)
        self.assertEqual(best_of_n(rng, CFG, 16).tokens, 64)
        self.assertEqual(staged_search(rng, CFG, 4, 2).completions, 32)


class TestStrategies(unittest.TestCase):
    def test_staged_beats_best_of_n_same_budget(self):
        staged = acc(lambda r, c: staged_search(r, c, 4, 2))
        bon = acc(lambda r, c: best_of_n(r, c, 16))
        self.assertGreater(staged["accuracy"], bon["accuracy"] + 0.02)

    def test_anchor_prevents_drift(self):
        anchored = acc(lambda r, c: staged_search(r, c, 4, 2))
        drifting = acc(lambda r, c: staged_search(r, c, 4, 2, anchor=False))
        self.assertGreater(anchored["accuracy"],
                           drifting["accuracy"] + 0.05)
        self.assertGreater(anchored["anchor_used"], 0.4)

    def test_more_stages_more_drift(self):
        cfg8 = with_cfg(CFG, stages=8)
        anchored = acc(lambda r, c: staged_search(r, c, 2, 1), cfg8)
        drifting = acc(lambda r, c: staged_search(r, c, 2, 1, anchor=False),
                       cfg8)
        self.assertGreater(anchored["accuracy"] - drifting["accuracy"], 0.12)

    def test_beam_needs_aligned_signal(self):
        aligned = acc(lambda r, c: beam_search(r, c, 4, 4),
                      with_cfg(CFG, signal_corr=1.0))
        deceptive = acc(lambda r, c: beam_search(r, c, 4, 4),
                        with_cfg(CFG, signal_corr=-0.4))
        staged = acc(lambda r, c: staged_search(r, c, 4, 2))
        self.assertGreater(aligned["accuracy"], staged["accuracy"])
        self.assertLess(deceptive["accuracy"], staged["accuracy"] - 0.1)

    def test_width_beats_completions_at_fixed_budget(self):
        wide = acc(lambda r, c: staged_search(r, c, 6, 1))    # 60 tokens
        deep = acc(lambda r, c: staged_search(r, c, 2, 4))    # 56 tokens
        self.assertGreater(wide["accuracy"], deep["accuracy"])
        # ...even though deep prunes far more accurately.
        self.assertLess(deep["p_regret_per_stage"],
                        wide["p_regret_per_stage"])

    def test_reward_noise_hurts_everyone(self):
        clean = acc(lambda r, c: staged_search(r, c, 4, 2),
                    with_cfg(CFG, reward_noise=0.0))
        noisy = acc(lambda r, c: staged_search(r, c, 4, 2),
                    with_cfg(CFG, reward_noise=2.0))
        self.assertGreater(clean["accuracy"], noisy["accuracy"] + 0.15)

    def test_pass_at_bounds_accuracy(self):
        bon = acc(lambda r, c: best_of_n(r, c, 16))
        self.assertGreaterEqual(bon["pass_at"], bon["accuracy"])
        self.assertGreater(bon["pass_at"], 0.95)

    def test_bon_invariant_to_persistence(self):
        low = acc(lambda r, c: best_of_n(r, c, 16),
                  with_cfg(CFG, persistence=0.0))
        high = acc(lambda r, c: best_of_n(r, c, 16),
                   with_cfg(CFG, persistence=0.95))
        self.assertAlmostEqual(low["accuracy"], high["accuracy"], delta=0.04)

    def test_strategy_validation(self):
        rng = random.Random(0)
        with self.assertRaises(ValueError):
            best_of_n(rng, CFG, 0)
        with self.assertRaises(ValueError):
            beam_search(rng, CFG, 4, 4, signal="bogus")
        with self.assertRaises(ValueError):
            staged_search(rng, CFG, 0, 2)


if __name__ == "__main__":
    unittest.main()
