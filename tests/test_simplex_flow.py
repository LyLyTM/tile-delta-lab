import math
import random
import unittest

from tile_delta.simplex_flow import (
    clip_renorm,
    corrupt_mean,
    decode,
    dirichlet_posterior,
    evaluate_recovery,
    gram,
    gram_condition,
    peaked_posterior,
    perturbed_centers,
    posterior_mean,
    project_simplex,
    random_centers,
    recover_least_squares,
    recover_linear,
    residual_norm,
    sharpen,
    simplex_centers,
)


class TestSimplexGeometry(unittest.TestCase):
    def test_centers_are_regular_simplex(self):
        for k in (2, 3, 10, 50):
            centers = simplex_centers(k, scale=2.0)
            for c in centers:
                self.assertAlmostEqual(sum(c), 0.0, places=12)
                self.assertAlmostEqual(
                    math.sqrt(sum(x * x for x in c)),
                    2.0 * math.sqrt(1 - 1 / k), places=12)
            d = math.dist(centers[0], centers[1])
            self.assertAlmostEqual(d, 2.0 * math.sqrt(2), places=12)

    def test_gram_spectrum(self):
        g = gram(simplex_centers(10, scale=3.0))
        for i in range(10):
            for j in range(10):
                expect = 9.0 * ((1.0 if i == j else 0.0) - 0.1)
                self.assertAlmostEqual(g[i][j], expect, places=10)
        self.assertAlmostEqual(gram_condition(simplex_centers(10)), 1.0, places=6)

    def test_exact_recovery_no_noise(self):
        rng = random.Random(7)
        for k in (2, 10, 100):
            centers = simplex_centers(k, scale=1.7)
            for _ in range(50):
                p = dirichlet_posterior(rng, k, 0.7)
                q = recover_linear(posterior_mean(p, centers), scale=1.7)
                self.assertLess(max(abs(a - b) for a, b in zip(p, q)), 1e-12)

    def test_mean_norm_encodes_confidence(self):
        centers = simplex_centers(10, scale=2.0)
        uniform = [0.1] * 10
        self.assertAlmostEqual(
            math.sqrt(sum(x * x for x in posterior_mean(uniform, centers))),
            0.0, places=12)
        one_hot = [1.0] + [0.0] * 9
        m = posterior_mean(one_hot, centers)
        self.assertAlmostEqual(sum(x * x for x in m), 4.0 * 0.9, places=12)


class TestDecoders(unittest.TestCase):
    def test_projection_is_simplex_and_idempotent(self):
        rng = random.Random(3)
        for _ in range(200):
            v = [rng.gauss(0, 1) for _ in range(12)]
            p = project_simplex(v)
            self.assertAlmostEqual(sum(p), 1.0, places=10)
            self.assertTrue(all(x >= 0 for x in p))
            self.assertLess(max(abs(a - b) for a, b in
                                zip(p, project_simplex(p))), 1e-12)

    def test_projection_beats_clip_in_l2(self):
        rng = random.Random(4)
        for _ in range(200):
            v = [rng.gauss(0, 1) for _ in range(8)]
            dp = math.dist(v, project_simplex(v))
            dc = math.dist(v, clip_renorm(v))
            self.assertLessEqual(dp, dc + 1e-12)

    def test_shrinkage_preserves_argmax(self):
        rng = random.Random(5)
        centers = simplex_centers(10)
        for alpha in (0.05, 0.3, 0.9, 2.0):
            for _ in range(100):
                p, _ = peaked_posterior(rng, 10, 0.6)
                m = corrupt_mean(posterior_mean(p, centers), rng, alpha=alpha)
                q = decode(m, method="linear")
                self.assertEqual(max(range(10), key=lambda i: q[i]),
                                 max(range(10), key=lambda i: p[i]))

    def test_sharpen_inverts_shrinkage_direction(self):
        p = [0.7, 0.2, 0.1]
        self.assertGreater(sharpen(p, 0.5)[0], p[0])
        self.assertLess(sharpen(p, 2.0)[0], p[0])
        self.assertAlmostEqual(sum(sharpen(p, 0.5)), 1.0, places=12)


class TestGeneralCenters(unittest.TestCase):
    def test_least_squares_exact_for_random_centers(self):
        rng = random.Random(11)
        centers = random_centers(8, 20, rng)
        for _ in range(30):
            p = dirichlet_posterior(rng, 8, 1.0)
            q = recover_least_squares(posterior_mean(p, centers), centers)
            self.assertLess(max(abs(a - b) for a, b in zip(p, q)), 1e-9)

    def test_random_centers_worse_conditioned_than_simplex(self):
        rng = random.Random(12)
        conds = [gram_condition(random_centers(10, 10, rng)) for _ in range(10)]
        self.assertTrue(all(c > 1.5 for c in conds))

    def test_residual_detects_open_set(self):
        rng = random.Random(13)
        centers = simplex_centers(10)
        p = dirichlet_posterior(rng, 10, 1.0)
        self.assertLess(residual_norm(posterior_mean(p, centers), centers), 1e-9)
        # A novel class centre orthogonal-ish to the simplex hull: shift
        # along the all-ones direction, which the hull never reaches.
        novel = [x + 0.5 for x in centers[0]]
        self.assertGreater(residual_norm(novel, centers), 1.0)

    def test_perturbed_centers_bias_recovery(self):
        rng = random.Random(14)
        centers = simplex_centers(10)
        drifted = perturbed_centers(centers, 0.05, rng)
        p = dirichlet_posterior(rng, 10, 1.0)
        q = recover_least_squares(posterior_mean(p, drifted), centers)
        self.assertGreater(sum(abs(a - b) for a, b in zip(p, q)), 1e-3)


class TestMetrics(unittest.TestCase):
    def test_perfect_recovery_metrics(self):
        rng = random.Random(15)
        samples = [peaked_posterior(rng, 10, 0.8) for _ in range(50)]
        m = evaluate_recovery(samples, [p for p, _ in samples])
        self.assertEqual(m.argmax_acc, 1.0)
        self.assertEqual(m.label_acc, 1.0)
        self.assertAlmostEqual(m.l1, 0.0, places=12)

    def test_noise_creates_negative_mass_linear_only(self):
        rng = random.Random(16)
        centers = simplex_centers(10)
        samples = [peaked_posterior(rng, 10, 0.5) for _ in range(200)]
        means = [corrupt_mean(posterior_mean(p, centers), rng, sigma=0.2)
                 for p, _ in samples]
        lin = evaluate_recovery(samples, [decode(m, method="linear") for m in means])
        proj = evaluate_recovery(samples, [decode(m, method="project") for m in means])
        self.assertGreater(lin.neg_mass, 0.05)
        self.assertEqual(proj.neg_mass, 0.0)
        self.assertLess(proj.l1, lin.l1)


if __name__ == "__main__":
    unittest.main()
