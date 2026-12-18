import dataclasses
import unittest

from tile_delta.ray_lift import (
    RayConfig,
    decode_rank_one,
    generate_rays,
    lift_cost,
    make_prototypes,
    run_decoder,
)


class TestRayLift(unittest.TestCase):
    def test_deterministic_per_seed(self):
        cfg = RayConfig()
        protos = make_prototypes(cfg, 3)
        self.assertEqual(generate_rays(cfg, 3, 50, protos),
                         generate_rays(cfg, 3, 50, protos))
        self.assertNotEqual(generate_rays(cfg, 3, 50, protos),
                            generate_rays(cfg, 4, 50, protos))

    def test_rank_one_same_class_every_depth(self):
        # The rank-one theorem: positive scalar weights cannot flip argmax.
        cfg = RayConfig(feature_noise=0.0, leak=0.3)
        protos = make_prototypes(cfg, 0)
        for ray in generate_rays(cfg, 0, 200, protos):
            pred = decode_rank_one(ray, cfg, protos)
            self.assertEqual(pred[0], pred[1])
            self.assertEqual(pred[0], ray.classes[0])  # foreground wins

    def test_rank_one_occluded_near_zero_multi_head_recovers(self):
        cfg = RayConfig()
        r1 = run_decoder("rank_one", cfg, count=1000)
        mh = run_decoder("multi_head", cfg, count=1000)
        self.assertLess(r1.occluded_acc, 0.05)
        self.assertGreater(mh.occluded_acc, 0.85)
        self.assertGreater(mh.all_correct, 0.75)

    def test_leak_flips_rank_one_only_when_it_dominates(self):
        weak = run_decoder("rank_one", RayConfig(leak=0.5), count=1000)
        strong = run_decoder("rank_one", RayConfig(leak=1.2), count=1000)
        self.assertGreater(weak.foreground_acc, 0.85)
        self.assertLess(strong.foreground_acc, 0.35)   # now occluded wins
        self.assertGreater(strong.occluded_acc, 0.7)
        self.assertLess(strong.all_correct, 0.05)     # never both

    def test_depth_aware_reads_leak_but_needs_it(self):
        no_leak = run_decoder("depth_aware", RayConfig(leak=0.0), count=1000)
        leak = run_decoder("depth_aware", RayConfig(leak=0.5), count=1000)
        self.assertLess(no_leak.occluded_acc, 0.3)    # guessing 2nd class
        self.assertGreater(leak.occluded_acc, 0.5)

    def test_depth_aware_gate_protects_same_class_rays(self):
        base = RayConfig(same_class_frac=0.5)
        ungated = run_decoder("depth_aware", base, count=1000)
        gated = run_decoder(
            "depth_aware",
            dataclasses.replace(base, depth_aware_gate=0.6),
            count=1000,
        )
        self.assertGreater(gated.all_correct, ungated.all_correct + 0.15)
        # ...but the same gate costs accuracy when classes always differ
        diff = RayConfig(same_class_frac=0.0)
        gated_diff = run_decoder(
            "depth_aware",
            dataclasses.replace(diff, depth_aware_gate=0.6),
            count=1000,
        )
        self.assertLess(gated_diff.all_correct,
                        run_decoder("depth_aware", diff, count=1000).all_correct)

    def test_bias_only_helps_favoured_class(self):
        cfg = RayConfig(depth_tail=0.05, bias_strength=0.2)
        m = run_decoder("rank_one_bias", cfg, count=2000)
        # occluded class is uniform over 5 non-foreground classes; bias
        # toward class 0 can only ever recover roughly its share
        self.assertGreater(m.occluded_acc, 0.1)
        self.assertLess(m.occluded_acc, 0.25)

    def test_neighbours_need_majority_visibility(self):
        few = run_decoder("neighbours", RayConfig(visible_frac=0.3), count=1000)
        many = run_decoder("neighbours", RayConfig(visible_frac=0.65), count=1000)
        self.assertLess(few.occluded_acc, 0.05)
        self.assertGreater(many.occluded_acc, 0.95)
        # stronger aggregation cannot fix a minority: it amplifies the
        # foreground majority just as much
        strong = run_decoder(
            "neighbours",
            RayConfig(visible_frac=0.3, neighbour_weight=4.0),
            count=1000,
        )
        self.assertLess(strong.occluded_acc, 0.05)

    def test_fewer_heads_than_layers_loses_deepest(self):
        m = run_decoder("multi_head", RayConfig(layers=3, heads=2), count=1000)
        self.assertGreater(m.layer_acc[1], 0.8)
        self.assertLess(m.layer_acc[2], 0.05)
        full = run_decoder("multi_head", RayConfig(layers=3, heads=3), count=1000)
        self.assertGreater(full.layer_acc[2], 0.8)

    def test_routing_noise_and_close_layers_break_multi_head(self):
        clean = run_decoder("multi_head", RayConfig(routing_noise=0.0), count=1000)
        noisy = run_decoder("multi_head", RayConfig(routing_noise=5.0), count=1000)
        self.assertLess(noisy.all_correct, clean.all_correct - 0.3)
        close = run_decoder("multi_head", RayConfig(depth_gap=1), count=1000)
        far = run_decoder("multi_head", RayConfig(depth_gap=6), count=1000)
        self.assertLess(close.all_correct, far.all_correct - 0.3)

    def test_same_class_rays_are_free_for_rank_one(self):
        m = run_decoder("rank_one", RayConfig(same_class_frac=1.0), count=1000)
        self.assertGreater(m.all_correct, 0.95)

    def test_lift_cost_scales_with_heads(self):
        cfg = RayConfig()
        one, four = lift_cost(cfg, 1), lift_cost(cfg, 4)
        self.assertEqual(four["feature_vectors"], 4 * one["feature_vectors"])
        self.assertEqual(four["routing_weights"], 4 * one["routing_weights"])


if __name__ == "__main__":
    unittest.main()
