import math
import random
import unittest

from tile_delta.seal_kv import (
    effective_bits,
    generate_keys,
    hadamard,
    lloyd_levels,
    mse,
    offset_estimates,
    reconstruct,
    retrieval_accuracy,
    scalar_quantize,
    tail_fraction,
    trellis_quantize,
    trellis_subsets,
    uniform_levels,
)


class TestSealKV(unittest.TestCase):
    def test_stream_shapes_and_offset_sharing(self):
        st = generate_keys(tokens=64, channels=8, seed=1)
        self.assertEqual(len(st.keys), 64)
        self.assertEqual(len(st.keys[0]), 8)
        # neighbouring offsets nearly identical, distant ones drift apart
        near = abs(st.offsets[1][0] - st.offsets[0][0])
        far = abs(st.offsets[63][0] - st.offsets[0][0])
        self.assertLess(near, 0.2)
        self.assertGreater(far, near)

    def test_no_offset_no_drift_is_plain_gaussian(self):
        st = generate_keys(tokens=4000, channels=4, offset_strength=0.0,
                           drift=0.0, scale_imbalance=0.0, seed=2)
        vals = [v for row in st.keys for v in row]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        self.assertAlmostEqual(mean, 0.0, delta=0.05)
        self.assertAlmostEqual(var, 1.0, delta=0.08)

    def test_uniform_levels(self):
        lv = uniform_levels(2, 3.0)
        self.assertEqual(len(lv), 4)
        self.assertAlmostEqual(lv[0], -2.25)
        self.assertAlmostEqual(lv[-1], 2.25)

    def test_lloyd_beats_uniform_on_gaussian(self):
        rng = random.Random(0)
        xs = [rng.gauss(0, 1) for _ in range(20000)]
        for bits in (2, 3):
            u = scalar_quantize(xs, uniform_levels(bits, 3.0))
            l = scalar_quantize(xs, lloyd_levels(bits))
            mse_u = sum((a - b) ** 2 for a, b in zip(xs, u)) / len(xs)
            mse_l = sum((a - b) ** 2 for a, b in zip(xs, l)) / len(xs)
            self.assertLess(mse_l, mse_u)

    def test_hadamard_is_own_inverse_and_preserves_norm(self):
        v = [1.0, -2.0, 3.0, 0.5, 0.0, 1.5, -1.0, 2.5]
        back = hadamard(hadamard(v))
        for a, b in zip(v, back):
            self.assertAlmostEqual(a, b, places=9)
        self.assertAlmostEqual(
            sum(x * x for x in hadamard(v)), sum(x * x for x in v), places=9)

    def test_rotation_cannot_remove_offset_energy(self):
        # a pure per-channel offset rotated keeps its total energy: rotation
        # spreads the offset, it does not subtract it
        mu = [2.0, -2.0, 2.0, -2.0, 2.0, -2.0, 2.0, -2.0]
        rot = hadamard(mu)
        self.assertAlmostEqual(sum(x * x for x in rot),
                               sum(x * x for x in mu), places=9)

    def test_trellis_subsets_exact_rate(self):
        for bits in (2, 3):
            subsets = trellis_subsets(bits, 0.65 if bits == 2 else 0.4,
                                      3.1 if bits == 2 else 4.1)
            self.assertEqual(len(subsets), 4)
            for _, pts in subsets:
                self.assertEqual(len(pts), 2 ** (2 * bits - 1))

    def test_trellis_output_length_and_finite(self):
        rng = random.Random(1)
        vals = [rng.gauss(0, 1) for _ in range(255)]
        q = trellis_quantize(vals, 2)
        self.assertEqual(len(q), 255)
        self.assertTrue(all(math.isfinite(v) for v in q))

    def test_shorter_trellis_window_buys_rate(self):
        # resetting state each block frees the initial subset choice:
        # shorter window -> lower MSE but higher effective rate
        rng = random.Random(0)
        vals = [rng.gauss(0, 1) for _ in range(1024)]
        mses = {}
        for w in (1, 4, 64, None):
            q = trellis_quantize(vals, 2, window=w)
            mses[w] = sum((a - b) ** 2 for a, b in zip(vals, q)) / len(vals)
        self.assertLess(mses[1], mses[4])
        self.assertLess(mses[4], mses[None])
        self.assertAlmostEqual(effective_bits(2, 16), 3.0)

    def test_sealed_offset_beats_none_and_causal(self):
        for seed in range(3):
            st = generate_keys(seed=seed)
            none = mse(st, reconstruct(st, bits=2, offset_mode="none"))
            causal = mse(st, reconstruct(st, bits=2, offset_mode="causal"))
            sealed = mse(st, reconstruct(st, bits=2, offset_mode="sealed"))
            self.assertLess(sealed, causal)
            self.assertLess(causal, none)

    def test_sealed_mean_can_beat_oracle_offset(self):
        # block mean also absorbs the residual block mean (stored, so legal)
        sealed = oracle = 0.0
        for seed in range(6):
            st = generate_keys(seed=seed)
            sealed += mse(st, reconstruct(st, bits=2, offset_mode="sealed"))
            oracle += mse(st, reconstruct(st, bits=2, offset_mode="oracle"))
        self.assertLess(sealed, oracle)

    def test_zero_offset_sealing_is_nearly_free(self):
        st = generate_keys(offset_strength=0.0, drift=0.0, seed=0)
        none = mse(st, reconstruct(st, bits=3, offset_mode="none"))
        sealed = mse(st, reconstruct(st, bits=3, offset_mode="sealed"))
        self.assertLess(abs(sealed - none) / none, 0.35)

    def test_offset_estimates_modes(self):
        st = generate_keys(tokens=32, channels=4, seed=0)
        none = offset_estimates(st, "none", 16)
        self.assertTrue(all(v == 0.0 for row in none for v in row))
        oracle = offset_estimates(st, "oracle", 16)
        self.assertEqual(oracle[3], list(st.offsets[3]))
        sealed = offset_estimates(st, "sealed", 16)
        self.assertEqual(sealed[0], sealed[15])  # constant inside block
        with self.assertRaises(ValueError):
            offset_estimates(st, "bogus", 16)

    def test_retrieval_sealed_beats_none(self):
        st = generate_keys(channels=32, scale_imbalance=0.5, seed=1)
        none = retrieval_accuracy(
            st, reconstruct(st, bits=2, offset_mode="none"), noise=0.3)
        sealed = retrieval_accuracy(
            st, reconstruct(st, bits=2, offset_mode="sealed"), noise=0.3)
        self.assertGreater(sealed, none + 0.1)

    def test_effective_bits_and_tail(self):
        self.assertAlmostEqual(effective_bits(2, 64), 2.25)
        self.assertAlmostEqual(effective_bits(2, 256), 2.0625)
        self.assertAlmostEqual(tail_fraction(65536, 64), 63 / 131072)
        self.assertGreater(tail_fraction(256, 64), tail_fraction(65536, 64))

    def test_more_bits_less_mse(self):
        st = generate_keys(seed=0)
        m2 = mse(st, reconstruct(st, bits=2, offset_mode="sealed"))
        m3 = mse(st, reconstruct(st, bits=3, offset_mode="sealed"))
        self.assertLess(m3, m2)


if __name__ == "__main__":
    unittest.main()
