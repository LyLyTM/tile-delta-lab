import unittest

from tile_delta.null_expert import (
    bucket_round,
    calibrate_bias,
    controller_trace,
    dropped_value_fraction,
    expert_route_counts,
    implied_fixed_fraction,
    latency_proxy,
    make_slots,
    mask_at_bias,
    mask_oracle,
    mask_per_token_cap,
    mask_random,
    null_fraction,
    null_profile,
    padded_capacity,
    realized_share,
    saving_at_null,
    schedule_null_aware,
    schedule_padded,
)


class TestCalibration(unittest.TestCase):
    def setUp(self):
        self.slots = make_slots(n_tokens=2000)

    def test_zero_bias_means_no_nulls(self):
        # A zero-initialized null row never wins a slot whose predicted
        # value is positive: the 0.90-loss baseline starts at 0% null,
        # not at the target.
        self.assertEqual(null_fraction(self.slots, 0.0), 0.0)

    def test_calibration_hits_target(self):
        for target in (0.25, 0.5, 0.75):
            bias = calibrate_bias(self.slots, target)
            self.assertAlmostEqual(null_fraction(self.slots, bias), target,
                                   delta=0.01)

    def test_bias_monotone_in_target(self):
        biases = [calibrate_bias(self.slots, t) for t in (0.1, 0.5, 0.9)]
        self.assertLess(biases[0], biases[1])
        self.assertLess(biases[1], biases[2])

    def test_calibration_rejects_bad_target(self):
        with self.assertRaises(ValueError):
            calibrate_bias(self.slots, 1.0)


class TestDroppedValue(unittest.TestCase):
    def setUp(self):
        self.slots = make_slots(n_tokens=3000)

    def test_oracle_is_floor(self):
        for target in (0.25, 0.5, 0.75):
            oracle = dropped_value_fraction(
                self.slots, mask_oracle(self.slots, target))
            calib = dropped_value_fraction(
                self.slots,
                mask_at_bias(self.slots, calibrate_bias(self.slots, target)))
            self.assertLessEqual(oracle, calib + 1e-9)

    def test_perfect_prediction_equals_oracle(self):
        slots = make_slots(n_tokens=2000, pred_noise=0.0)
        calib = dropped_value_fraction(
            slots, mask_at_bias(slots, calibrate_bias(slots, 0.5)))
        oracle = dropped_value_fraction(slots, mask_oracle(slots, 0.5))
        self.assertAlmostEqual(calib, oracle, delta=0.01)

    def test_calibrated_beats_cap_and_random(self):
        target = 0.5
        calib = dropped_value_fraction(
            self.slots,
            mask_at_bias(self.slots, calibrate_bias(self.slots, target)))
        cap = dropped_value_fraction(
            self.slots, mask_per_token_cap(self.slots, target, 8))
        rand = dropped_value_fraction(
            self.slots, mask_random(self.slots, target))
        self.assertLess(calib, cap)
        self.assertLess(cap, rand)
        # Random dropping loses ~the null fraction of value.
        self.assertAlmostEqual(rand, target, delta=0.05)

    def test_prediction_noise_costs(self):
        drops = []
        for pn in (0.0, 0.45, 1.5):
            slots = make_slots(n_tokens=2000, pred_noise=pn)
            drops.append(dropped_value_fraction(
                slots, mask_at_bias(slots, calibrate_bias(slots, 0.5))))
        self.assertLess(drops[0], drops[1])
        self.assertLess(drops[1], drops[2])

    def test_cap_keeps_equal_slots_per_token(self):
        mask = mask_per_token_cap(self.slots, 0.5, 8)
        profile = null_profile(self.slots, mask, 8)
        self.assertEqual(profile.tokens_all_null, 0.0)
        self.assertEqual(profile.mean_real_per_token, 4.0)


class TestProfile(unittest.TestCase):
    def test_nulls_concentrate_on_easy_and_late(self):
        slots = make_slots(n_tokens=3000)
        mask = mask_at_bias(slots, calibrate_bias(slots, 0.5))
        p = null_profile(slots, mask, 8)
        self.assertGreater(p.null_frac_easy, p.null_frac_hard + 0.3)
        self.assertGreater(p.null_frac_last_slot, p.null_frac_first_slot)
        self.assertAlmostEqual(p.mean_real_per_token, 4.0, delta=0.05)


class TestDriftAndController(unittest.TestCase):
    def test_calibrated_bias_drifts_under_shift(self):
        bias = calibrate_bias(make_slots(n_tokens=2000, seed=1), 0.5)
        shifted = make_slots(n_tokens=2000, seed=2,
                             need_easy=0.6, need_hard=3.2)
        self.assertLess(null_fraction(shifted, bias), 0.35)

    def test_controller_recovers_target(self):
        bias = calibrate_bias(make_slots(n_tokens=2000, seed=1), 0.5)
        batches = [make_slots(n_tokens=2000, seed=100 + i,
                              need_easy=0.6, need_hard=3.2)
                   for i in range(8)]
        trace = controller_trace(batches, 0.5, bias, gain=2.0)
        self.assertLess(trace[0][1], 0.35)
        self.assertAlmostEqual(trace[-1][1], 0.5, delta=0.06)


class TestScheduling(unittest.TestCase):
    def setUp(self):
        self.slots = make_slots(n_tokens=4096, expert_skew=0.8)
        self.mask = mask_at_bias(
            self.slots, calibrate_bias(self.slots, 0.5))

    def test_padded_ignores_nulls_and_drops_overflow(self):
        pad = schedule_padded(self.slots, 64, 8)
        self.assertEqual(pad.messages, len(self.slots))
        self.assertEqual(pad.processed, 64 * padded_capacity(4096, 8, 64))
        # Skewed popularity overflows static capacity.
        self.assertGreater(pad.dropped_overflow, 0)

    def test_null_aware_processes_only_real(self):
        na = schedule_null_aware(self.slots, self.mask, 64, 8, bucket=1)
        real = sum(1 for m in self.mask if not m)
        self.assertEqual(na.processed, real)
        self.assertEqual(na.messages, real)
        self.assertEqual(na.dropped_overflow, 0)

    def test_bucket_rounding_wastes_small_batches(self):
        self.assertEqual(bucket_round(64, 1024), 1024)
        self.assertEqual(bucket_round(131072, 1024), 131072)
        self.assertEqual(bucket_round(100, 1), 100)

    def test_balancing_fixes_skew_straggler(self):
        balanced = schedule_null_aware(self.slots, self.mask, 64, 8,
                                       balance=True)
        static = schedule_null_aware(self.slots, self.mask, 64, 8,
                                     balance=False)
        self.assertLess(balanced.max_device_load,
                        0.6 * static.max_device_load)
        self.assertAlmostEqual(balanced.max_device_load,
                               balanced.mean_device_load, delta=150)

    def test_route_counts_sum_to_real(self):
        counts = expert_route_counts(self.slots, self.mask, 64)
        self.assertEqual(sum(counts), sum(1 for m in self.mask if not m))


class TestInversion(unittest.TestCase):
    def test_implied_fixed_fraction(self):
        self.assertAlmostEqual(implied_fixed_fraction(0.5, 0.436), 0.128,
                               places=9)

    def test_realized_share(self):
        self.assertAlmostEqual(realized_share(0.352, 0.436), 0.807, delta=0.001)
        self.assertAlmostEqual(realized_share(0.436, 0.436), 1.0)

    def test_saving_at_null(self):
        self.assertAlmostEqual(saving_at_null(0.5, 0.128, 1.0), 0.436,
                               places=9)

    def test_latency_proxy_baseline_and_floor(self):
        self.assertAlmostEqual(latency_proxy(1.0, 1.0), 1.0)
        # Even at 100% null the fixed share remains.
        self.assertAlmostEqual(latency_proxy(0.0, 0.0), 0.128)


if __name__ == "__main__":
    unittest.main()
