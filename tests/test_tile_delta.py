import unittest

from tile_delta import (
    DetectorConfig,
    MovingObject,
    SceneConfig,
    detect,
    dilate,
    evaluate,
    render_scene,
    tile_grid,
)


def still_scene(**kw):
    return render_scene(SceneConfig(objects=[], frames=20, **kw))


class TestGridAndHalo(unittest.TestCase):
    def test_grid_rounds_up(self):
        self.assertEqual(tile_grid(192, 144, 16), (12, 9))
        self.assertEqual(tile_grid(190, 140, 16), (12, 9))

    def test_halo_dilates_and_clips(self):
        self.assertEqual(len(dilate({(5, 5)}, 12, 9, 1)), 9)
        self.assertEqual(len(dilate({(0, 0)}, 12, 9, 1)), 4)
        self.assertEqual(dilate({(5, 5)}, 12, 9, 0), {(5, 5)})

    def test_invalid_config_rejected(self):
        frames = still_scene()
        for bad in (
            DetectorConfig(tile=0),
            DetectorConfig(threshold=-1),
            DetectorConfig(halo=-1),
            DetectorConfig(strategy="nope"),
            DetectorConfig(strategy="ema", ema_alpha=0),
        ):
            with self.assertRaises(ValueError):
                detect(frames, bad)


class TestDetectorBehaviour(unittest.TestCase):
    def test_first_frame_fully_processed(self):
        frames = still_scene()
        results = detect(frames, DetectorConfig())
        self.assertEqual(results[0].processed_fraction, 1.0)

    def test_static_scene_flags_almost_nothing(self):
        frames = still_scene(noise_sigma=3.0)
        metrics = evaluate(frames, detect(frames, DetectorConfig()), tile=16)
        self.assertLess(metrics.flagged_fraction, 0.01)
        self.assertLess(metrics.processed_fraction, 0.05)

    def test_moving_objects_recalled_cheaply(self):
        frames = render_scene(SceneConfig(frames=90))
        metrics = evaluate(frames, detect(frames, DetectorConfig()), tile=16)
        self.assertGreater(metrics.event_recall, 0.95)
        # Three small objects on a 12x9 grid: change-proportional cost must
        # stay well under full-frame encoding.
        self.assertLess(metrics.processed_fraction, 0.45)
        self.assertGreater(metrics.speedup(fixed_overhead=0.10), 2.0)

    def test_median_correction_cancels_illumination_cycle(self):
        frames = render_scene(SceneConfig(frames=90, illumination_amplitude=30.0, illumination_period=40.0))
        naive = evaluate(frames, detect(frames, DetectorConfig(strategy="prev")), tile=16)
        fixed = evaluate(frames, detect(frames, DetectorConfig(strategy="median")), tile=16)
        self.assertGreater(naive.flagged_fraction, 0.5)
        self.assertLess(fixed.flagged_fraction, 0.25)
        self.assertGreater(fixed.event_recall, 0.9)

    def test_ema_catches_slow_object_prev_misses(self):
        slow = [MovingObject(x=20, y=60, w=12, h=16, vx=0.4, vy=0.0, contrast=60)]
        frames = render_scene(SceneConfig(frames=140, objects=slow))
        prev = evaluate(frames, detect(frames, DetectorConfig(strategy="prev")), tile=16)
        ema = evaluate(frames, detect(frames, DetectorConfig(strategy="ema")), tile=16)
        self.assertGreater(ema.event_recall, prev.event_recall + 0.3)

    def test_stopped_object_absorption_tradeoff(self):
        obj = [MovingObject(x=20, y=60, w=12, h=16, vx=2.0, vy=0.0,
                            contrast=60, stop_at=25, resume_at=110)]
        frames = render_scene(SceneConfig(frames=140, objects=obj))
        keep = detect(frames, DetectorConfig(strategy="ema"))
        absorb = detect(frames, DetectorConfig(strategy="ema", ema_absorb_flagged=True))
        # While stopped (frames 60-100): keeping flagged tiles out of the
        # background flags the object forever; absorbing lets it fade.
        keep_flagged = sum(len(r.flagged) for r in keep[60:100])
        absorb_flagged = sum(len(r.flagged) for r in absorb[60:100])
        self.assertGreater(keep_flagged, absorb_flagged + 20)

    def test_higher_threshold_trades_recall_for_cost(self):
        frames = render_scene(SceneConfig(frames=90))
        loose = evaluate(frames, detect(frames, DetectorConfig(threshold=2.0)), tile=16)
        strict = evaluate(frames, detect(frames, DetectorConfig(threshold=20.0)), tile=16)
        self.assertLess(strict.processed_fraction, loose.processed_fraction)
        self.assertLessEqual(strict.event_recall, loose.event_recall)

    def test_deterministic_replay(self):
        a = render_scene(SceneConfig(frames=20))
        b = render_scene(SceneConfig(frames=20))
        self.assertEqual([f.pixels for f in a], [f.pixels for f in b])
        self.assertEqual([f.boxes for f in a], [f.boxes for f in b])

    def test_evaluate_rejects_misalignment(self):
        frames = still_scene()
        with self.assertRaises(ValueError):
            evaluate(frames, detect(frames, DetectorConfig())[:-1], tile=16)


if __name__ == "__main__":
    unittest.main()
