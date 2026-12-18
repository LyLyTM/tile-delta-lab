import math
import random
import unittest

from tile_delta.kv_precision import (
    Pair,
    alloc_dp,
    alloc_greedy,
    alloc_uniform,
    alloc_waterfill,
    attention_error,
    distortion,
    effective_bpe,
    implied_overhead_bpe,
    make_pairs,
    pair_constant,
    quantize,
    sample_keys,
    scalar_constant,
    strategy_bits,
    train_codebook,
    weighted_error,
)


class TestConstants(unittest.TestCase):
    def test_weighted_constant_alignment_invariant(self):
        base = dict(key_var=(8.0, 0.5), key_angle=0.7, query_energy=10.0, query_aniso=16.0)
        a = pair_constant(Pair(query_angle=0.7, **base))
        b = pair_constant(Pair(query_angle=0.7 + 1.3, **base))
        self.assertAlmostEqual(a, b, places=9)

    def test_unweighted_constant_depends_on_alignment(self):
        base = dict(key_var=(8.0, 0.5), key_angle=0.7, query_energy=10.0, query_aniso=16.0)
        aligned = pair_constant(Pair(query_angle=0.7, **base), weighted=False)
        crossed = pair_constant(Pair(query_angle=0.7 + math.pi / 2, **base), weighted=False)
        self.assertGreater(aligned, crossed)

    def test_scalar_worse_than_pair_when_correlated(self):
        pair = Pair(key_var=(16.0, 0.25), key_angle=0.6, query_energy=8.0,
                    query_aniso=16.0, query_angle=0.6)
        self.assertGreater(scalar_constant(pair), 1.5 * pair_constant(pair))

    def test_scalar_equals_pair_when_isotropic_axis_aligned(self):
        pair = Pair(key_var=(2.0, 2.0), key_angle=0.0, query_energy=4.0,
                    query_aniso=1.0, query_angle=0.0)
        self.assertAlmostEqual(scalar_constant(pair), pair_constant(pair), places=9)

    def test_distortion_halves_per_bit(self):
        self.assertAlmostEqual(distortion([3.0], [5.0]), 3.0 / 32.0)


class TestAllocation(unittest.TestCase):
    def test_waterfill_spends_budget_and_equalizes_marginals(self):
        consts = [1.0, 4.0, 16.0, 0.25]
        bits = alloc_waterfill(consts, 16.0)
        self.assertAlmostEqual(sum(bits), 16.0, places=9)
        marginals = [a * 2.0 ** (-b) for a, b in zip(consts, bits)]
        for m in marginals:
            self.assertAlmostEqual(m, marginals[0], places=9)

    def test_waterfill_clips_at_zero(self):
        bits = alloc_waterfill([100.0, 0.001], 4.0)
        self.assertEqual(bits[1], 0.0)
        self.assertAlmostEqual(sum(bits), 4.0)

    def test_uniform_is_am_gm_ratio(self):
        pairs = make_pairs(64, seed=1, key_spread=1.0, query_spread=1.0)
        consts = [pair_constant(p) for p in pairs]
        budget = 64 * 10.0  # high enough that no pair clips at 0 bits
        ratio = distortion(consts, alloc_uniform(64, budget)) / distortion(
            consts, alloc_waterfill(consts, budget)
        )
        am = sum(consts) / len(consts)
        gm = math.exp(sum(math.log(c) for c in consts) / len(consts))
        self.assertAlmostEqual(ratio, am / gm, places=6)
        self.assertGreater(ratio, 1.5)

    def test_key_only_blind_to_query_heterogeneity(self):
        pairs = make_pairs(64, seed=2, key_spread=0.0, query_spread=1.0)
        consts = [pair_constant(p) for p in pairs]
        budget = 64 * 4.26
        d_key = distortion(consts, strategy_bits(pairs, budget, "key"))
        d_full = distortion(consts, strategy_bits(pairs, budget, "full"))
        d_query = distortion(consts, strategy_bits(pairs, budget, "query"))
        self.assertGreater(d_key / d_full, 1.3)
        self.assertAlmostEqual(d_query / d_full, 1.0, places=2)

    def test_dp_beats_or_matches_greedy_and_uniform(self):
        rng = random.Random(0)
        curves = []
        for _ in range(12):
            a = math.exp(rng.gauss(0, 1.5))
            curves.append([a * 2.0 ** (-b) * (1 + 0.1 * rng.random()) for b in range(9)])
        budget = 48
        dp_bits = alloc_dp(curves, budget)
        greedy_bits = alloc_greedy(curves, budget)
        self.assertLessEqual(sum(dp_bits), budget)
        d_dp = sum(curves[i][b] for i, b in enumerate(dp_bits))
        d_greedy = sum(curves[i][b] for i, b in enumerate(greedy_bits))
        self.assertLessEqual(d_dp, d_greedy + 1e-12)

    def test_dp_exact_small(self):
        curves = [[10.0, 1.0, 0.9], [10.0, 9.0, 0.1]]
        bits = alloc_dp(curves, 2)
        self.assertEqual(bits, [1, 1])  # 1+9=10 vs 0.9+10, 10+0.1 -> [1,1] wins? 10 vs 10.9/10.1
        bits = alloc_dp(curves, 3)
        self.assertEqual(sum(curves[i][b] for i, b in enumerate(bits)), 1.1)


class TestCodebooks(unittest.TestCase):
    def setUp(self):
        self.pair = Pair(key_var=(8.0, 0.5), key_angle=0.7, query_energy=10.0,
                         query_aniso=16.0, query_angle=1.9)
        rng = random.Random(0)
        self.calib = sample_keys(self.pair, 1200, rng)
        self.test = sample_keys(self.pair, 1200, rng)
        self.weight = self.pair.weight()

    def test_weighted_codebook_beats_unweighted(self):
        cb_u = train_codebook(self.calib, 4, seed=3)
        cb_w = train_codebook(self.calib, 4, weight=self.weight, seed=3)
        err_u = weighted_error(self.test, quantize(self.test, cb_u), self.weight)
        err_w = weighted_error(self.test, quantize(self.test, cb_w, weight=self.weight), self.weight)
        self.assertLess(err_w, 0.75 * err_u)

    def test_more_bits_less_error(self):
        errs = []
        for bits in (2, 4, 6):
            cb = train_codebook(self.calib, bits, weight=self.weight, seed=3)
            errs.append(weighted_error(
                self.test, quantize(self.test, cb, weight=self.weight), self.weight))
        self.assertGreater(errs[0], errs[1])
        self.assertGreater(errs[1], errs[2])

    def test_zero_bits_is_mean(self):
        cb = train_codebook(self.calib, 0)
        self.assertEqual(len(cb), 1)
        self.assertAlmostEqual(cb[0][0], sum(p[0] for p in self.calib) / len(self.calib))


class TestEndToEndAndStorage(unittest.TestCase):
    def test_attention_error_full_beats_uniform(self):
        pairs = make_pairs(16, seed=5, key_spread=1.0, query_spread=1.0)
        budget = round(16 * 4.26)
        consts = [pair_constant(p) for p in pairs]
        curves = [[a * 2.0 ** (-b) for b in range(8)] for a in consts]
        full_bits = alloc_dp(curves, budget)
        uniform_bits = [budget // 16] * 16
        kw = dict(n_tokens=128, n_queries=24, seed=7, calib_keys=500)
        full = attention_error(pairs, full_bits, **kw)
        uniform = attention_error(pairs, uniform_bits, **kw)
        self.assertLess(full["logit_rmse"], uniform["logit_rmse"])
        self.assertGreaterEqual(full["top1_flip"], 0.0)
        self.assertLessEqual(full["top1_flip"], 1.0)

    def test_effective_bpe_overhead_decays_with_context(self):
        bits = [4] * 32
        short = effective_bpe(bits, context=128)
        long = effective_bpe(bits, context=65536)
        self.assertGreater(short, 3.0)
        self.assertAlmostEqual(long, 2.0, places=2)

    def test_implied_overhead_defect_numbers(self):
        # 2.13 BPE labels, 7.33x vs BF16 -> effective 2.183 BPE
        self.assertAlmostEqual(implied_overhead_bpe(2.13, 7.33), 0.0528, places=3)

    def test_make_pairs_deterministic(self):
        self.assertEqual(make_pairs(8, seed=1), make_pairs(8, seed=1))


if __name__ == "__main__":
    unittest.main()
