"""TraCE-style anchor/candidate rescue vs score-only decoding.

Synthetic event streams (3 tiny targets, 60 steps, intermittent weak
responses, dense weak background).  Every cell averages 20 seeds.
Run: python3 benchmarks/bench_trace_events.py   (~30 s)
"""

import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tile_delta.trace_events import (  # noqa: E402
    DecodeConfig,
    StreamConfig,
    decode_rescue,
    decode_threshold,
    evaluate,
    generate_stream,
)

SEEDS = range(20)
DC = DecodeConfig()


def avg(cfg, decode):
    ms = [evaluate(ev := generate_stream(cfg, s), decode(ev)) for s in SEEDS]
    n = len(ms)
    return (sum(m.precision for m in ms) / n, sum(m.recall for m in ms) / n,
            sum(m.f1 for m in ms) / n, sum(m.false_kept for m in ms) / n)


def row(label, cfg, decode):
    p, r, f1, fp = avg(cfg, decode)
    print(f"  {label:<34} P {p:.3f}  R {r:.3f}  F1 {f1:.3f}  false {fp:7.1f}")


def main():
    base = StreamConfig()
    print("1. Score-only threshold vs anchor/candidate rescue (noise 8/step)")
    for tau in (0.25, 0.4, 0.55, 0.75):
        row(f"threshold tau={tau}", base,
            lambda ev, t=tau: decode_threshold(ev, t))
    row("rescue (anchors define, cand. join)", base,
        lambda ev: decode_rescue(ev, DC))
    row("rescue + feedback (cand. shape fit)", base,
        lambda ev: decode_rescue(ev, DC, feedback=True))

    print("\n2. Background density: threshold drowns, rescue degrades slowly")
    for noise in (2, 8, 20, 40):
        cfg = dataclasses.replace(base, noise_per_step=noise)
        row(f"noise {noise}/step threshold 0.4", cfg,
            lambda ev: decode_threshold(ev, 0.4))
        row(f"noise {noise}/step rescue", cfg,
            lambda ev: decode_rescue(ev, DC))

    print("\n3. Anchor starvation: rescue needs anchors to exist")
    for frac in (0.1, 0.2, 0.35, 0.6):
        cfg = dataclasses.replace(base, anchor_frac=frac)
        row(f"anchor_frac {frac} rescue", cfg,
            lambda ev: decode_rescue(ev, DC))

    print("\n4. Curved targets vs linear trajectory fit")
    for turn in (0.0, 0.01, 0.02, 0.04):
        cfg = dataclasses.replace(base, turn_rate=turn)
        row(f"turn {turn} rad/step rescue", cfg,
            lambda ev: decode_rescue(ev, DC))
        row(f"turn {turn} rad/step fit_window=8", cfg,
            lambda ev: decode_rescue(
                ev, dataclasses.replace(DC, fit_window=8)))

    print("\n5. Decoy ray diverging from target 0: does feedback get poisoned?")
    for bend in (0.03, 0.06, 0.1):
        cfg = dataclasses.replace(base, decoy=True, decoy_bend=bend)
        row(f"decoy bend {bend} rescue", cfg,
            lambda ev: decode_rescue(ev, DC))
        row(f"decoy bend {bend} feedback", cfg,
            lambda ev: decode_rescue(ev, DC, feedback=True))

    print("\n6. Admission radius and fragment filter")
    for radius in (1.0, 1.5, 2.5, 4.0, 6.0):
        row(f"radius {radius}px", base,
            lambda ev, r=radius: decode_rescue(
                ev, dataclasses.replace(DC, radius=r)))
    for min_anchors in (1, 2, 4, 8):
        row(f"min_anchors {min_anchors}", base,
            lambda ev, m=min_anchors: decode_rescue(ev, dataclasses.replace(
                DC, min_anchors=m, min_span=0.0 if m < 4 else 10.0)))

    print("\n7. Candidate score floor: geometry cannot rescue the unproposed")
    for ct in (0.0, 0.15, 0.25, 0.4):
        row(f"candidate_tau {ct}", base,
            lambda ev, c=ct: decode_rescue(
                ev, dataclasses.replace(DC, candidate_tau=c)))


if __name__ == "__main__":
    main()
