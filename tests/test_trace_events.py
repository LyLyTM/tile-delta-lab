import dataclasses
import unittest

from tile_delta.trace_events import (
    DecodeConfig,
    Event,
    StreamConfig,
    decode_anchor_only,
    decode_rescue,
    decode_threshold,
    evaluate,
    generate_stream,
    link_anchors,
)


def hand_stream():
    """One straight target: anchors at t=0,10,20,30; weak events between."""
    events = []
    for t in range(0, 31, 5):
        strong = t % 10 == 0
        events.append(Event(float(t), 10.0 + t, 20.0,
                            0.9 if strong else 0.4, True, 0))
    # weak background far away, and a lone false anchor
    events.append(Event(15.0, 100.0, 80.0, 0.4, False))
    events.append(Event(15.0, 110.0, 10.0, 0.95, False))
    return events


class TestTraceEvents(unittest.TestCase):
    def test_deterministic_per_seed(self):
        a = generate_stream(StreamConfig(), 7)
        b = generate_stream(StreamConfig(), 7)
        self.assertEqual(a, b)
        self.assertNotEqual(a, generate_stream(StreamConfig(), 8))

    def test_rescue_recovers_weak_events_on_track(self):
        events = hand_stream()
        kept = decode_rescue(events, DecodeConfig())
        m = evaluate(events, kept)
        self.assertEqual(m.recall, 1.0)  # weak on-track events rescued
        self.assertEqual(m.false_kept, 0)  # far weak + lone anchor dropped

    def test_anchor_only_misses_weak_events(self):
        events = hand_stream()
        m = evaluate(events, decode_anchor_only(events, DecodeConfig()))
        self.assertLess(m.recall, 0.6)
        self.assertEqual(m.false_kept, 1)  # lone false anchor kept

    def test_threshold_cannot_separate(self):
        events = hand_stream()
        # Any tau either keeps the far weak background or drops weak target.
        for tau in (0.3, 0.5, 0.85):
            m = evaluate(events, decode_threshold(events, tau))
            self.assertTrue(m.false_kept > 0 or m.recall < 1.0)

    def test_fragment_filter_drops_short_tracks(self):
        events = hand_stream()
        tracks = link_anchors(events, DecodeConfig())
        self.assertEqual(len(tracks), 2)  # target track + lone false anchor
        kept = decode_rescue(events, dataclasses.replace(
            DecodeConfig(), min_anchors=1, min_span=0.0))
        self.assertEqual(evaluate(events, kept).false_kept, 1)

    def test_candidate_below_candidate_tau_never_rescued(self):
        events = hand_stream()
        events.append(Event(12.0, 22.0, 20.0, 0.1, True, 0))
        kept = decode_rescue(events, DecodeConfig())
        self.assertNotIn(len(events) - 1, kept)

    def test_candidate_outside_span_not_rescued(self):
        events = hand_stream()
        events.append(Event(55.0, 65.0, 20.0, 0.4, True, 0))  # on the line, late
        kept = decode_rescue(events, DecodeConfig())
        self.assertNotIn(len(events) - 1, kept)

    def test_radius_gates_admission(self):
        events = hand_stream()
        events.append(Event(15.0, 25.0, 24.0, 0.4, False))  # 4 px off track
        kept = decode_rescue(events, DecodeConfig())  # radius 2.5
        self.assertNotIn(len(events) - 1, kept)
        kept = decode_rescue(events, dataclasses.replace(
            DecodeConfig(), radius=5.0))
        self.assertIn(len(events) - 1, kept)

    def test_rescue_beats_best_threshold_on_synthetic_stream(self):
        cfg, dc = StreamConfig(), DecodeConfig()
        rescue_f1, best_thr_f1 = 0.0, 0.0
        for seed in range(10):
            events = generate_stream(cfg, seed)
            rescue_f1 += evaluate(events, decode_rescue(events, dc)).f1
            best_thr_f1 += max(
                evaluate(events, decode_threshold(events, tau)).f1
                for tau in (0.25, 0.4, 0.55, 0.75))
        self.assertGreater(rescue_f1, best_thr_f1 + 2.0)  # >0.2 per stream

    def test_anchor_starvation_collapses_rescue(self):
        dc = DecodeConfig()
        rich = dataclasses.replace(StreamConfig(), anchor_frac=0.35)
        poor = dataclasses.replace(StreamConfig(), anchor_frac=0.1)
        def mean_recall(cfg):
            return sum(evaluate(ev := generate_stream(cfg, s),
                                decode_rescue(ev, dc)).recall
                       for s in range(10)) / 10
        self.assertLess(mean_recall(poor), mean_recall(rich) - 0.3)


if __name__ == "__main__":
    unittest.main()
