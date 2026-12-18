import math
import unittest

from tile_delta.append_distortion import (
    Block,
    alloc_greedy,
    alloc_uniform,
    coeff_current,
    coeff_future,
    coeff_partition,
    common_scale_error,
    distortion,
    implied_partition_share,
    make_blocks,
    output_mean,
    simulate,
    strategy_bits,
)

AV = tuple(1.5 if d == 0 else 0.0 for d in range(8))


def run(strategy, share=0.3, lever=1.5, mlf=0.4, lam=1.0, budget=64, seeds=16):
    av = tuple(lever if d == 0 else 0.0 for d in range(8))
    cur = fut = pv = 0.0
    for seed in range(seeds):
        blocks = make_blocks(seed=seed, mean_like_frac=mlf)
        bits = strategy_bits(
            blocks, budget, strategy, lam=lam, append_share=share, append_value=av
        )
        r = simulate(blocks, bits, append_share=share, append_value=av,
                     trials=250, seed=seed)
        cur += r["current_mse"]
        fut += r["future_mse"]
        pv += r["log_partition_var"]
    return cur / seeds, fut / seeds, pv / seeds


class TestAppendDistortion(unittest.TestCase):
    def test_masses_sum_to_one(self):
        blocks = make_blocks(seed=3)
        self.assertAlmostEqual(sum(b.mass for b in blocks), 1.0)

    def test_common_scale_invisible_now(self):
        for scale in (0.5, 0.8, 1.2, 2.0):
            self.assertEqual(common_scale_error(scale, 0.0, 1.5), 0.0)

    def test_common_scale_exposed_on_append(self):
        errs = [common_scale_error(1.2, s, 1.5) for s in (0.1, 0.3, 0.5)]
        self.assertTrue(all(e > 0 for e in errs))
        self.assertLess(errs[0], errs[1])
        self.assertLess(errs[1], errs[2])
        # symmetric in log scale to first order
        self.assertAlmostEqual(
            common_scale_error(1.2, 0.3, 1.5),
            common_scale_error(1 / 1.2, 0.3, 1.5),
            delta=0.01,
        )

    def test_mean_like_block_invisible_currently(self):
        blocks = [
            Block(0.5, (0.0, 0.0), 1.0),   # centroid at the output mean
            Block(0.25, (2.0, 0.0), 1.0),
            Block(0.25, (-2.0, 0.0), 1.0),
        ]
        cur = coeff_current(blocks)
        part = coeff_partition(blocks)
        # equal partition coefficients, very unequal current coefficients
        self.assertAlmostEqual(part[0], 4 * part[1])
        self.assertLess(cur[0], cur[1])  # despite twice the mass

    def test_future_coeff_restores_mean_like_lever(self):
        blocks = [Block(0.5, (0.0, 0.0), 1.0), Block(0.25, (2.0, 0.0), 1.0),
                  Block(0.25, (-2.0, 0.0), 1.0)]
        cur = coeff_current(blocks)
        fut = coeff_future(blocks, 0.8, (3.0, 0.0))
        self.assertGreater(fut[0] / max(cur[0], 1e-12), fut[1] / cur[1])

    def test_greedy_respects_budget_and_floor(self):
        blocks = make_blocks(seed=0)
        bits = strategy_bits(blocks, 64, "aod")
        self.assertEqual(sum(bits), 64)
        self.assertGreaterEqual(min(bits), 1)
        self.assertLessEqual(max(bits), 8)

    def test_floor_budget_makes_strategies_identical(self):
        blocks = make_blocks(seed=0)
        for strat in ("current", "aod", "partition"):
            self.assertEqual(strategy_bits(blocks, 32, strat), [1] * 32)

    def test_greedy_beats_uniform_on_its_own_objective(self):
        blocks = make_blocks(seed=1)
        cur = coeff_current(blocks)
        self.assertLess(
            distortion(cur, alloc_greedy(cur, 64)),
            distortion(cur, alloc_uniform(32, 64)),
        )

    def test_aod_cuts_partition_variance(self):
        _, _, pv_cur = run("current")
        _, _, pv_aod = run("aod")
        _, _, pv_part = run("partition")
        self.assertLess(pv_aod, pv_cur)
        self.assertLess(pv_part, pv_aod)

    def test_aod_trades_current_for_future_at_high_share(self):
        cur_c, fut_c, _ = run("current", share=0.8, mlf=0.8)
        cur_a, fut_a, _ = run("aod", share=0.8, mlf=0.8)
        self.assertGreater(cur_a, cur_c)   # pays now
        self.assertLess(fut_a, fut_c * 0.85)  # wins after append

    def test_no_mean_like_no_gain(self):
        _, fut_c, _ = run("current", share=0.8, mlf=0.0)
        _, fut_a, _ = run("aod", share=0.8, mlf=0.0)
        self.assertAlmostEqual(fut_a / fut_c, 1.0, delta=0.05)

    def test_lambda_too_large_hurts(self):
        _, fut1, _ = run("aod", lam=1.0)
        _, fut30, _ = run("aod", lam=30.0)
        self.assertGreater(fut30, fut1)

    def test_lever_amplifies_aod_gain(self):
        _, fc0, _ = run("current", lever=0.0)
        _, fa0, _ = run("aod", lever=0.0)
        _, fc3, _ = run("current", lever=3.0)
        _, fa3, _ = run("aod", lever=3.0)
        self.assertGreater(fa0 / fc0, fa3 / fc3)

    def test_independent_blocks_average_out(self):
        def pv(nb, corr):
            total = 0.0
            for seed in range(8):
                blocks = make_blocks(n_blocks=nb, seed=seed)
                r = simulate(blocks, alloc_uniform(nb, 2 * nb), trials=300,
                             seed=seed, correlated=corr)
                total += r["log_partition_var"]
            return total / 8

        self.assertLess(pv(128, 0.0), pv(8, 0.0) * 0.5)
        # shared-codebook correlation does not average out
        self.assertGreater(pv(128, 1.0), pv(128, 0.0) * 5)

    def test_oracle_bounds_aod_at_matched_share(self):
        _, fut_a, _ = run("aod", share=0.5)
        _, fut_o, _ = run("oracle", share=0.5)
        self.assertLessEqual(fut_o, fut_a * 1.05)

    def test_implied_partition_share(self):
        self.assertAlmostEqual(implied_partition_share(0.10), 0.20)
        self.assertAlmostEqual(implied_partition_share(0.12), 0.24)
        with self.assertRaises(ValueError):
            implied_partition_share(0.6)

    def test_unknown_strategy_rejected(self):
        with self.assertRaises(ValueError):
            strategy_bits(make_blocks(seed=0), 64, "nope")


if __name__ == "__main__":
    unittest.main()
