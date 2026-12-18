import math
import unittest

from tile_delta.depth_interaction import (
    coeff_mse,
    fit_slope,
    gate_fit,
    gate_value,
    interaction_coeff,
    make_blocks,
    optimal_coeff,
    predicted_slope,
    residual_scale,
    run_depth,
    simulate,
)


class TestScales(unittest.TestCase):
    def test_residual_scales(self):
        self.assertAlmostEqual(residual_scale("depth_mup", 100), 0.1)
        self.assertAlmostEqual(residual_scale("completep", 100), 0.01)
        self.assertAlmostEqual(residual_scale("depth_mup", 1), 1.0)

    def test_bad_scheme(self):
        with self.assertRaises(ValueError):
            residual_scale("nope", 8)
        with self.assertRaises(ValueError):
            residual_scale("depth_mup", 0)

    def test_coeff_modes(self):
        self.assertAlmostEqual(
            interaction_coeff("depth_mup", 64, "tied"), 0.125)
        self.assertAlmostEqual(
            interaction_coeff("completep", 64, "tied"), 1 / 64)
        self.assertAlmostEqual(
            interaction_coeff("completep", 64, "independent", c=0.7), 0.7)
        self.assertEqual(interaction_coeff("depth_mup", 64, "parallel"), 0.0)
        with self.assertRaises(ValueError):
            interaction_coeff("depth_mup", 64, "nope")

    def test_predicted_slopes(self):
        self.assertEqual(predicted_slope("depth_mup", "tied"), -0.5)
        self.assertEqual(predicted_slope("completep", "tied"), -1.5)
        self.assertEqual(predicted_slope("depth_mup", "independent"), 0.0)
        self.assertEqual(predicted_slope("completep", "independent"), -0.5)


class TestSimulation(unittest.TestCase):
    def test_parallel_has_zero_interaction(self):
        blocks = make_blocks(32, seed=0)
        m = simulate(blocks, "depth_mup", "parallel")
        self.assertEqual(m.accumulated_rms, 0.0)
        self.assertEqual(m.per_block_rms, 0.0)

    def test_independent_beats_tied_deep(self):
        for scheme in ("depth_mup", "completep"):
            tied = run_depth(256, scheme, "tied", seeds=(0, 1))
            indep = run_depth(256, scheme, "independent", seeds=(0, 1))
            self.assertGreater(indep["accumulated_rms"],
                               5 * tied["accumulated_rms"])

    def test_ratio_matches_inverse_residual_scale(self):
        # Independent/tied accumulated ratio ~ 1/a_L: sqrt(L) or L.
        for scheme, expect in (("depth_mup", 16.0), ("completep", 256.0)):
            tied = run_depth(256, scheme, "tied", seeds=(0, 1))
            indep = run_depth(256, scheme, "independent", seeds=(0, 1))
            ratio = indep["accumulated_rms"] / tied["accumulated_rms"]
            self.assertGreater(ratio, 0.5 * expect)
            self.assertLess(ratio, 2.0 * expect)

    def test_depth_slopes(self):
        depths = [16, 64, 256]
        for scheme, mode in (("depth_mup", "tied"),
                             ("completep", "tied"),
                             ("depth_mup", "independent"),
                             ("completep", "independent")):
            vals = [run_depth(L, scheme, mode, seeds=(0, 1))
                    ["accumulated_rms"] for L in depths]
            slope = fit_slope(depths, vals)
            self.assertAlmostEqual(slope, predicted_slope(scheme, mode),
                                   delta=0.25)

    def test_completep_stream_stable(self):
        shallow = run_depth(16, "completep", "independent", seeds=(0, 1))
        deep = run_depth(256, "completep", "independent", seeds=(0, 1))
        self.assertLess(deep["final_rms"], 1.5)
        self.assertLess(abs(deep["final_rms"] - shallow["final_rms"]), 0.3)

    def test_independent_coeff_does_not_blow_stream(self):
        tied = run_depth(256, "depth_mup", "tied", seeds=(0, 1))
        indep = run_depth(256, "depth_mup", "independent", seeds=(0, 1))
        self.assertLess(indep["final_rms"], 1.3 * tied["final_rms"])
        self.assertGreater(indep["mean_input_rms"],
                           tied["mean_input_rms"])

    def test_coherence_near_incoherent(self):
        r = run_depth(128, "depth_mup", "independent", seeds=(0, 1, 2))
        self.assertGreater(r["coherence"], 0.7)
        self.assertLess(r["coherence"], 1.5)

    def test_triangle_bound(self):
        blocks = make_blocks(64, seed=1)
        m = simulate(blocks, "depth_mup", "independent")
        bound = residual_scale("depth_mup", 64) * 64 * m.per_block_rms
        self.assertLessEqual(m.accumulated_rms, bound + 1e-12)

    def test_bigger_c_bigger_interaction(self):
        blocks = make_blocks(64, seed=2)
        small = simulate(blocks, "depth_mup", "independent", c=0.25)
        big = simulate(blocks, "depth_mup", "independent", c=2.0)
        self.assertGreater(big.per_block_rms, 2 * small.per_block_rms)

    def test_fit_slope_exact_power_law(self):
        depths = [4, 16, 64, 256]
        self.assertAlmostEqual(
            fit_slope(depths, [d ** -0.5 for d in depths]), -0.5, places=9)


class TestCoeffSensitivity(unittest.TestCase):
    def test_optimum_is_minimum(self):
        c_star = optimal_coeff(gain=1.0, noise=0.5)
        self.assertAlmostEqual(c_star, 0.8)
        self.assertLess(coeff_mse(c_star), coeff_mse(0.0))
        self.assertLess(coeff_mse(c_star), coeff_mse(2.0))

    def test_more_noise_smaller_optimum(self):
        self.assertGreater(optimal_coeff(noise=0.1),
                           optimal_coeff(noise=1.0))
        self.assertLess(optimal_coeff(noise=2.0), 0.25)


class TestGates(unittest.TestCase):
    def test_gate_signs(self):
        self.assertGreater(gate_value("sigmoid", -5.0), 0.0)
        self.assertLess(gate_value("linear", -2.0), 0.0)
        self.assertLess(gate_value("signed_silu", -1.0), 0.0)
        self.assertGreater(gate_value("signed_silu", 2.0), 1.0)

    def test_signed_silu_negative_floor(self):
        worst = min(gate_value("signed_silu", -0.01 * i)
                    for i in range(2000))
        self.assertGreater(worst, -0.29)
        self.assertLess(worst, -0.27)

    def test_signed_gates_beat_sigmoid_when_negatives(self):
        sig = gate_fit("sigmoid", neg_frac=0.4, n=2000)
        lin = gate_fit("linear", neg_frac=0.4, n=2000)
        silu = gate_fit("signed_silu", neg_frac=0.4, n=2000)
        self.assertLess(lin["mse"], silu["mse"])
        self.assertLess(silu["mse"], sig["mse"])
        self.assertEqual(sig["frac_negative_gate"], 0.0)
        self.assertGreater(lin["frac_negative_gate"], 0.3)

    def test_sigmoid_fine_when_all_positive(self):
        sig = gate_fit("sigmoid", neg_frac=0.0, n=2000)
        lin = gate_fit("linear", neg_frac=0.0, n=2000)
        self.assertLess(sig["mse"], lin["mse"])


if __name__ == "__main__":
    unittest.main()
