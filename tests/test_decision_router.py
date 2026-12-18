import math
import random
import unittest

from tile_delta.decision_router import (
    DecisionConfig,
    abstain_by_score,
    abstain_metrics,
    apply_temperature,
    attention_cost,
    compress_state,
    entropy,
    evaluate,
    fit_temperature,
    make_case,
    make_projection,
    margin,
    optimal_threshold,
    route_permutation_averaged,
    route_separate,
    route_shared,
    softmax,
    utilities_from_state,
)


def collect(n_cases=300, n_questions=4, seed=7, cfg=None):
    cfg = cfg or DecisionConfig()
    rng = random.Random(seed)
    cases = [make_case(rng, cfg, n_questions) for _ in range(n_cases)]
    labels = [q.label for c in cases for q in c.questions]
    return cfg, rng, cases, labels


class TestBasics(unittest.TestCase):
    def test_softmax_sums_to_one(self):
        probs = softmax([1.0, 2.0, -3.0, 0.5])
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        self.assertEqual(max(range(4), key=lambda i: probs[i]), 1)

    def test_full_rank_projection_is_identity(self):
        rng = random.Random(1)
        basis = make_projection(rng, 8, 8)
        state = [rng.gauss(0, 1) for _ in range(8)]
        out = compress_state(state, basis)
        for a, b in zip(state, out):
            self.assertAlmostEqual(a, b, places=9)

    def test_projection_shrinks_norm(self):
        rng = random.Random(2)
        basis = make_projection(rng, 24, 4)
        state = [rng.gauss(0, 1) for _ in range(24)]
        out = compress_state(state, basis)
        self.assertLess(
            math.sqrt(sum(x * x for x in out)),
            math.sqrt(sum(x * x for x in state)),
        )

    def test_utilities_from_state_matches_case(self):
        cfg, rng, cases, _ = collect(n_cases=5)
        case = cases[0]
        for q in case.questions:
            got = utilities_from_state(case.state, q, cfg)
            for a, b in zip(got, q.utilities):
                self.assertAlmostEqual(a, b, places=12)


class TestRouters(unittest.TestCase):
    def test_separate_beats_tiny_bottleneck(self):
        cfg, rng, cases, labels = collect()
        sep = [p for c in cases for p in route_separate(rng, c, cfg)]
        basis = make_projection(random.Random(3), cfg.dim, 2)
        shr = [p for c in cases for p in route_shared(rng, c, cfg, basis)]
        self.assertGreater(evaluate(sep, labels).accuracy,
                           evaluate(shr, labels).accuracy + 0.05)

    def test_shared_full_rank_no_state_noise_matches_separate(self):
        cfg = DecisionConfig(state_noise=0.0)
        _, rng, cases, labels = collect(cfg=cfg)
        basis = make_projection(random.Random(4), cfg.dim, cfg.dim)
        shr = [p for c in cases for p in route_shared(rng, c, cfg, basis)]
        sep = [p for c in cases for p in route_separate(rng, c, cfg)]
        self.assertAlmostEqual(evaluate(shr, labels).accuracy,
                               evaluate(sep, labels).accuracy, delta=0.03)

    def test_position_bias_hurts_and_permutation_fixes(self):
        cfg, rng, cases, labels = collect()
        biased = [p for c in cases
                  for p in route_separate(rng, c, cfg, position_bias=1.2)]
        fixed = [p for c in cases
                 for p in route_permutation_averaged(rng, c, cfg, 1.2)]
        clean = [p for c in cases for p in route_separate(rng, c, cfg)]
        acc_b = evaluate(biased, labels).accuracy
        acc_f = evaluate(fixed, labels).accuracy
        acc_c = evaluate(clean, labels).accuracy
        self.assertLess(acc_b, acc_c - 0.02)
        self.assertGreater(acc_f, acc_b + 0.02)
        self.assertAlmostEqual(acc_f, acc_c, delta=0.03)


class TestCalibration(unittest.TestCase):
    def test_overconfidence_inflates_ece_not_accuracy(self):
        cfg, rng, cases, labels = collect()
        base = [p for c in cases for p in route_separate(rng, c, cfg)]
        hot = [p for c in cases
               for p in route_separate(rng, c, cfg, scale=3.0)]
        m_base, m_hot = evaluate(base, labels), evaluate(hot, labels)
        self.assertAlmostEqual(m_base.accuracy, m_hot.accuracy, delta=0.02)
        self.assertGreater(m_hot.ece, m_base.ece + 0.05)
        self.assertGreater(m_hot.nll, m_base.nll)

    def test_temperature_scaling_recovers_scale(self):
        cfg, rng, cases, labels = collect(n_cases=500)
        hot = [p for c in cases
               for p in route_separate(rng, c, cfg, scale=3.0)]
        scores = [[math.log(max(p, 1e-12)) for p in probs] for probs in hot]
        temp = fit_temperature(scores, labels)
        # scores were multiplied by 3, so fitted T should land near 3
        self.assertGreater(temp, 2.0)
        self.assertLess(temp, 4.5)
        fixed = apply_temperature(hot, temp)
        self.assertLess(evaluate(fixed, labels).ece,
                        evaluate(hot, labels).ece)
        self.assertAlmostEqual(evaluate(fixed, labels).accuracy,
                               evaluate(hot, labels).accuracy, places=9)

    def test_brier_and_nll_bounds(self):
        cfg, rng, cases, labels = collect()
        probs = [p for c in cases for p in route_separate(rng, c, cfg)]
        m = evaluate(probs, labels)
        self.assertGreaterEqual(m.brier, 0.0)
        self.assertLessEqual(m.brier, 2.0)
        self.assertGreater(m.nll, 0.0)
        self.assertGreater(m.accuracy, 1.0 / cfg.options)


class TestAbstention(unittest.TestCase):
    def test_optimal_threshold_formula(self):
        self.assertAlmostEqual(optimal_threshold(1.0, 0.2), 0.8)
        self.assertAlmostEqual(optimal_threshold(10.0, 1.0), 0.9)
        self.assertAlmostEqual(optimal_threshold(1.0, 2.0), 0.0)
        with self.assertRaises(ValueError):
            optimal_threshold(0.0, 0.1)

    def test_higher_threshold_trades_coverage_for_accuracy(self):
        cfg, rng, cases, labels = collect(n_cases=500)
        probs = [p for c in cases for p in route_separate(rng, c, cfg)]
        low = abstain_metrics(probs, labels, 0.3)
        high = abstain_metrics(probs, labels, 0.9)
        self.assertGreater(low.coverage, high.coverage)
        self.assertGreaterEqual(high.selective_accuracy,
                                low.selective_accuracy)

    def test_entropy_and_margin_scores(self):
        self.assertAlmostEqual(entropy([1.0, 0.0]), 0.0)
        self.assertAlmostEqual(entropy([0.5, 0.5]), math.log(2))
        self.assertAlmostEqual(margin([0.7, 0.2, 0.1]), 0.5)
        cfg, rng, cases, labels = collect(n_cases=200)
        probs = [p for c in cases for p in route_separate(rng, c, cfg)]
        m = abstain_by_score(probs, labels, entropy, 0.5,
                             higher_is_confident=False)
        self.assertGreater(m.coverage, 0.0)
        self.assertLess(m.coverage, 1.0)


class TestCost(unittest.TestCase):
    def test_shared_cheaper_and_gap_grows_with_questions(self):
        sep1 = attention_cost(4096, 128, 1, shared=False)
        shr1 = attention_cost(4096, 128, 1, shared=True)
        sep16 = attention_cost(4096, 128, 16, shared=False)
        shr16 = attention_cost(4096, 128, 16, shared=True)
        self.assertLess(shr16 / sep16, shr1 / sep1)
        self.assertLess(shr16, sep16 / 4)


if __name__ == "__main__":
    unittest.main()
