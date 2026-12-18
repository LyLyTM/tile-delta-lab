import math
import random
import unittest

from tile_delta.cluster_attention import (
    Cluster,
    aggregate,
    attention_output,
    bytes_fetched,
    estimate_first,
    estimate_second_diag,
    estimate_second_full,
    estimate_weighted,
    exact_score,
    exact_weighted,
    implied_fixed_share,
    log_ratio,
    make_cluster,
    make_query,
    rank_clusters,
    retrieval_sweep,
)


def trial(sigma=1.0, shape="gaussian", rho=0.0, n=256, dim=32, seed=0,
          direction=None, value_corr=0.0):
    rng = random.Random(seed)
    c = make_cluster(rng, n, dim, sigma, shape, rho=rho,
                     value_corr=value_corr)
    q = make_query(rng, dim, 1.0, direction=direction)
    return c, q


class TestEstimates(unittest.TestCase):
    def test_zero_spread_all_exact(self):
        c, q = trial(sigma=0.0)
        ex = exact_score(c, q)
        self.assertAlmostEqual(estimate_first(c, q), ex)
        self.assertAlmostEqual(estimate_second_diag(c, q), ex)
        self.assertAlmostEqual(estimate_second_full(c, q), ex)

    def test_first_order_always_underestimates(self):
        # Jensen: n exp(q.mu) <= sum exp(q.k_i), strict when spread > 0
        for seed in range(10):
            c, q = trial(sigma=1.0, seed=seed)
            self.assertLess(estimate_first(c, q), exact_score(c, q))

    def test_first_order_bias_is_half_projection_variance(self):
        ratios = []
        for seed in range(30):
            c, q = trial(sigma=1.0, seed=seed)
            ratios.append(log_ratio(estimate_first(c, q), exact_score(c, q)))
        mean, _ = aggregate(ratios)
        self.assertAlmostEqual(mean, -0.5, delta=0.05)

    def test_second_order_gaussian_nearly_unbiased(self):
        ratios = []
        for seed in range(30):
            c, q = trial(sigma=1.0, seed=seed)
            ratios.append(log_ratio(estimate_second_diag(c, q),
                                    exact_score(c, q)))
        mean, sd = aggregate(ratios)
        self.assertAlmostEqual(mean, 0.0, delta=0.05)
        self.assertLess(sd, 0.1)

    def test_second_order_beats_first_at_large_spread(self):
        for seed in range(10):
            c, q = trial(sigma=2.0, seed=seed)
            ex = exact_score(c, q)
            self.assertLess(abs(log_ratio(estimate_second_diag(c, q), ex)),
                            abs(log_ratio(estimate_first(c, q), ex)))

    def test_diag_correction_blind_to_correlation(self):
        # equicorrelated keys, query aligned with the shared factor:
        # diagonal variance sees sigma^2, projection variance is far larger
        diag, full = [], []
        for seed in range(20):
            c, q = trial(sigma=0.3, rho=0.9, seed=seed,
                         direction=[1.0] * 32)
            ex = exact_score(c, q)
            diag.append(log_ratio(estimate_second_diag(c, q), ex))
            full.append(log_ratio(estimate_second_full(c, q), ex))
        self.assertLess(aggregate(diag)[0], -1.0)
        self.assertAlmostEqual(aggregate(full)[0], 0.0, delta=0.05)

    def test_full_equals_diag_when_uncorrelated(self):
        c, q = trial(sigma=1.0, seed=3)
        # sample covariance off-diagonals are small but nonzero; the two
        # estimates must still be close in log space
        self.assertAlmostEqual(
            math.log(estimate_second_full(c, q)
                     / estimate_second_diag(c, q)), 0.0, delta=0.1)

    def test_bounded_shape_overcorrected(self):
        # two-point projection: exact factor cosh(a) < exp(a^2/2)
        ratios = []
        for seed in range(30):
            c, q = trial(sigma=1.5, shape="two_point", n=512, dim=8,
                         seed=seed, direction=[1.0] + [0.0] * 7)
            ratios.append(log_ratio(estimate_second_diag(c, q),
                                    exact_score(c, q)))
        self.assertGreater(aggregate(ratios)[0], 0.15)

    def test_skewed_shape_undercorrected(self):
        ratios = []
        for seed in range(30):
            c, q = trial(sigma=1.5, shape="skewed", n=512, dim=8,
                         seed=seed, direction=[1.0] + [0.0] * 7)
            ratios.append(log_ratio(estimate_second_diag(c, q),
                                    exact_score(c, q)))
        self.assertLess(aggregate(ratios)[0], -1.0)

    def test_unknown_shape_rejected(self):
        with self.assertRaises(ValueError):
            make_cluster(random.Random(0), 4, 4, 1.0, "cauchy")


class TestWeightedAndRetrieval(unittest.TestCase):
    def test_value_aware_beats_denominator_only(self):
        plain, aware = [], []
        for seed in range(20):
            c, q = trial(sigma=1.0, seed=seed, direction=[1.0] * 32,
                         value_corr=2.0)
            exact_out = exact_weighted(c, q) / exact_score(c, q)
            den = estimate_second_diag(c, q)
            plain.append(abs(estimate_weighted(c, q) / den - exact_out))
            aware.append(abs(estimate_weighted(c, q, True) / den
                             - exact_out))
        self.assertLess(aggregate(aware)[0], aggregate(plain)[0] / 3)

    def _clusters(self, seed=100):
        rng = random.Random(seed)
        clusters = []
        for _ in range(64):
            centre = [rng.gauss(0, 0.7) for _ in range(32)]
            sigma = rng.choice([0.3, 0.6, 1.0, 1.5])
            clusters.append(make_cluster(rng, 128, 32, sigma,
                                         centre=centre, value_corr=1.0))
        return clusters, make_query(rng, 32, 1.0)

    def test_fetch_all_is_exact(self):
        clusters, q = self._clusters()
        out, den = attention_output(clusters, q, set(range(len(clusters))))
        exact_out, exact_den = attention_output(clusters, q)
        self.assertAlmostEqual(out, exact_out)
        self.assertAlmostEqual(den, exact_den)

    def test_second_order_ranking_beats_first(self):
        first_err, second_err = [], []
        for seed in range(100, 108):
            clusters, q = self._clusters(seed)
            f = retrieval_sweep(clusters, q, [0.25], "first")[0]
            s = retrieval_sweep(clusters, q, [0.25], "second")[0]
            first_err.append(f.output_error)
            second_err.append(s.output_error)
            self.assertAlmostEqual(s.fetched_fraction, 0.25)
        self.assertLess(aggregate(second_err)[0],
                        aggregate(first_err)[0])

    def test_ranking_is_permutation(self):
        clusters, q = self._clusters()
        self.assertEqual(sorted(rank_clusters(clusters, q, "second")),
                         list(range(len(clusters))))


class TestCostModel(unittest.TestCase):
    def test_summary_bytes_are_negligible(self):
        full = 8192 * 256 * 2
        summary_only = bytes_fetched(8192, 128, 64, 0.0)
        self.assertLess(summary_only, full * 0.01)
        quarter = bytes_fetched(8192, 128, 64, 0.25)
        self.assertAlmostEqual(quarter / full, 0.25, delta=0.01)

    def test_implied_fixed_share_inverts_amdahl(self):
        for fixed in (0.05, 0.14, 0.3):
            for fetched in (0.05, 0.25):
                speedup = 1.0 / (fixed + (1 - fixed) * fetched)
                self.assertAlmostEqual(
                    implied_fixed_share(speedup, fetched), fixed)


if __name__ == "__main__":
    unittest.main()
