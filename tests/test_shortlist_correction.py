import math
import unittest

from tile_delta.shortlist_correction import (
    acceptance_prob,
    argmax,
    dspruce_probs,
    expected_accepted,
    full_correction_probs,
    implied_alpha,
    implied_fixed_fraction,
    kl_divergence,
    make_logits,
    promotion_outcome,
    shortlist_renorm_probs,
    softmax,
    step_ops,
    tail_hit_probability,
    tail_mass,
    tail_stats,
    top_m,
    total_variation,
    zipf_tail_mass,
)


class TestExactness(unittest.TestCase):
    def test_dspruce_matches_full_softmax(self):
        logits = make_logits(2000, spread=1.0, seed=1)
        shortlist = top_m(logits, 32)
        deltas = {i: 0.7 * ((k % 5) - 2) for k, i in enumerate(shortlist)}
        got = dspruce_probs(logits, shortlist, deltas)
        want = full_correction_probs(logits, deltas)
        self.assertLess(max(abs(a - b) for a, b in zip(got, want)), 1e-12)
        self.assertAlmostEqual(sum(got), 1.0, places=12)

    def test_no_correction_is_identity(self):
        logits = make_logits(500, spread=0.8, seed=2)
        got = dspruce_probs(logits, top_m(logits, 16), {})
        self.assertLess(
            max(abs(a - b) for a, b in zip(got, softmax(logits))), 1e-12)

    def test_full_shortlist_has_empty_tail(self):
        logits = make_logits(50, seed=3)
        stats = tail_stats(logits, list(range(50)))
        self.assertEqual(stats.count, 0)
        got = dspruce_probs(logits, list(range(50)), {0: 1.0})
        want = full_correction_probs(logits, {0: 1.0})
        self.assertLess(max(abs(a - b) for a, b in zip(got, want)), 1e-12)

    def test_tail_stats_reconstruct_denominator(self):
        logits = make_logits(1000, spread=1.2, seed=4)
        shortlist = top_m(logits, 8)
        stats = tail_stats(logits, shortlist)
        self.assertEqual(stats.count, 1000 - 8)
        probs = softmax(logits)
        self.assertAlmostEqual(tail_mass(probs, shortlist),
                               tail_hit_probability(probs, shortlist))

    def test_huge_correction_stays_stable(self):
        logits = make_logits(1000, seed=5)
        shortlist = top_m(logits, 4)
        got = dspruce_probs(logits, shortlist, {shortlist[0]: 500.0})
        self.assertAlmostEqual(got[shortlist[0]], 1.0, places=9)
        got = dspruce_probs(logits, shortlist, {i: -500.0 for i in shortlist})
        self.assertAlmostEqual(sum(got), 1.0, places=9)
        self.assertLessEqual(tail_mass(got, shortlist), 1.0)
        self.assertGreater(tail_mass(got, shortlist), 0.99)


class TestRenormAlternative(unittest.TestCase):
    def test_renorm_tv_equals_tail_mass(self):
        logits = make_logits(4000, spread=1.0, seed=6)
        shortlist = top_m(logits, 16)
        deltas = {shortlist[0]: 0.5}
        truth = dspruce_probs(logits, shortlist, deltas)
        renorm = shortlist_renorm_probs(logits, shortlist, deltas)
        self.assertAlmostEqual(total_variation(truth, renorm),
                               tail_mass(truth, shortlist), places=12)
        self.assertEqual(kl_divergence(truth, renorm), math.inf)

    def test_renorm_inflates_shortlist_uniformly(self):
        logits = make_logits(2000, spread=0.7, seed=7)
        shortlist = top_m(logits, 8)
        truth = dspruce_probs(logits, shortlist, {})
        renorm = shortlist_renorm_probs(logits, shortlist, {})
        ratios = [renorm[i] / truth[i] for i in shortlist]
        self.assertLess(max(ratios) - min(ratios), 1e-9)
        self.assertGreater(ratios[0], 1.0)

    def test_zipf_tail_mass_monotone(self):
        masses = [zipf_tail_mass(32000, m, 1.0) for m in (4, 16, 64, 256)]
        self.assertEqual(masses, sorted(masses, reverse=True))
        self.assertGreater(zipf_tail_mass(32000, 16, 0.5),
                           zipf_tail_mass(32000, 16, 1.5))
        self.assertEqual(zipf_tail_mass(100, 100, 1.0), 0.0)


class TestMissedPromotion(unittest.TestCase):
    def test_outside_shortlist_cannot_be_promoted(self):
        logits = make_logits(4000, spread=1.0, seed=8, noise=0.0)
        out = promotion_outcome(logits, m=16, target_rank=100, boost=8.0)
        self.assertFalse(out["in_shortlist"])
        self.assertTrue(out["oracle_argmax"])
        self.assertFalse(out["dspruce_argmax"])
        self.assertGreater(out["oracle_prob"], 0.5)
        self.assertLess(out["dspruce_prob"], 0.01)

    def test_inside_shortlist_promotion_works(self):
        logits = make_logits(4000, spread=1.0, seed=8, noise=0.0)
        out = promotion_outcome(logits, m=16, target_rank=5, boost=8.0)
        self.assertTrue(out["in_shortlist"])
        self.assertTrue(out["oracle_argmax"])
        self.assertTrue(out["dspruce_argmax"])
        self.assertAlmostEqual(out["oracle_prob"], out["dspruce_prob"],
                               places=12)


class TestAcceptance(unittest.TestCase):
    def test_acceptance_is_one_minus_tv(self):
        logits = make_logits(1000, seed=9)
        p = softmax(logits)
        q = softmax([z + 0.3 for z in logits])
        self.assertAlmostEqual(acceptance_prob(p, q),
                               1.0 - total_variation(p, q), places=12)
        self.assertAlmostEqual(acceptance_prob(p, p), 1.0, places=12)

    def test_expected_accepted_geometric(self):
        self.assertAlmostEqual(expected_accepted([0.5] * 4),
                               0.5 + 0.25 + 0.125 + 0.0625)
        self.assertEqual(expected_accepted([]), 0.0)
        self.assertAlmostEqual(expected_accepted([1.0] * 10), 10.0)

    def test_implied_alpha_inverts(self):
        for length, block in [(12.0, 256), (4.0, 16), (0.5, 8)]:
            alpha = implied_alpha(length, block)
            self.assertAlmostEqual(expected_accepted([alpha] * block),
                                   length, places=6)
        self.assertEqual(implied_alpha(300.0, 256), 1.0)


class TestCost(unittest.TestCase):
    def test_step_ops_scaling(self):
        ops = step_ops(vocab=128000, m=32, block=16, branches=4)
        self.assertEqual(ops["full"], 16 * 4 * 128000)
        self.assertEqual(ops["dspruce"], 128000 + 16 * 4 * 32)
        self.assertLess(ops["dspruce"], ops["full"] / 50)
        # Doubling vocab doubles full cost, barely moves DSpruce per step.
        ops2 = step_ops(vocab=256000, m=32, block=16, branches=4)
        self.assertEqual(ops2["full"], 2 * ops["full"])
        self.assertLess(ops2["dspruce"] - ops["dspruce"], ops["dspruce"])

    def test_implied_fixed_fraction(self):
        # speedup 11.4x at work ratio 0.02 -> fixed share solves exactly.
        f = implied_fixed_fraction(11.4, 0.02)
        self.assertAlmostEqual(1.0 / (f + (1 - f) * 0.02), 11.4, places=9)
        with self.assertRaises(ValueError):
            implied_fixed_fraction(2.0, 1.0)

    def test_argmax_and_validation(self):
        self.assertEqual(argmax([0.1, 0.9, 0.2]), 1)
        with self.assertRaises(ValueError):
            make_logits(0)
        with self.assertRaises(ValueError):
            top_m([1.0], 0)
        with self.assertRaises(ValueError):
            step_ops(0, 1, 1)


if __name__ == "__main__":
    unittest.main()
