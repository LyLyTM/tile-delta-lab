"""Operating curve of a StreamDelta-style tile-diff front end.

Run:  python3 benchmarks/bench_tile_delta.py
Scenes are synthetic (192x144, 3 moving objects unless stated) so every
number is reproducible from the seed; they measure the *detector stage*
only, not any vision model.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tile_delta import DetectorConfig, MovingObject, SceneConfig, detect, evaluate, render_scene


def row(label, frames, cfg):
    m = evaluate(frames, detect(frames, cfg), tile=cfg.tile)
    print(
        f"{label:<46} processed {m.processed_fraction:6.3f}  flagged {m.flagged_fraction:6.3f}"
        f"  recall {m.event_recall:6.3f}  false/frame {m.false_tiles_per_frame:6.2f}"
        f"  speedup@10% {m.speedup(0.10):5.2f}x"
    )
    return m


def main() -> None:
    started = time.time()
    clean = render_scene(SceneConfig(frames=240))

    print("== 1. Threshold sweep, clean scene (noise sigma=3, tile=16, halo=1, median) ==")
    for thr in (3.0, 4.0, 4.5, 5.0, 6.0, 8.0, 10.0):
        row(f"threshold {thr}", clean, DetectorConfig(threshold=thr))

    print("\n== 2. What breaks which reference strategy (threshold 4.5) ==")
    conditions = {
        "clean": clean,
        "noise sigma=10": render_scene(SceneConfig(frames=240, noise_sigma=10.0)),
        "illumination cycle A=30 T=40": render_scene(
            SceneConfig(frames=240, illumination_amplitude=30.0, illumination_period=40.0)
        ),
        "camera jitter +-1px": render_scene(SceneConfig(frames=240, jitter=1)),
        "slow object 0.4px/frame": render_scene(
            SceneConfig(frames=240, objects=[
                MovingObject(x=20, y=60, w=12, h=16, vx=0.4, vy=0.1, contrast=60)])
        ),
        "small faint object 6x6 c=25": render_scene(
            SceneConfig(frames=240, objects=[
                MovingObject(x=20, y=60, w=6, h=6, vx=2.0, vy=1.0, contrast=25)])
        ),
    }
    for name, frames in conditions.items():
        for strategy in ("prev", "median", "ema"):
            row(f"{name} / {strategy}", frames, DetectorConfig(strategy=strategy))

    print("\n== 3. Tile size and halo (clean, median, threshold 4.5) ==")
    for tile in (8, 16, 32):
        for halo in (0, 1, 2):
            row(f"tile {tile} halo {halo}", clean, DetectorConfig(tile=tile, halo=halo))

    print("\n== 4. Stopped object: absorb into EMA background or not ==")
    stopped = render_scene(SceneConfig(frames=240, objects=[
        MovingObject(x=20, y=60, w=12, h=16, vx=2.0, vy=0.0, contrast=60,
                     stop_at=30, resume_at=180)]))
    for absorb in (False, True):
        cfg = DetectorConfig(strategy="ema", ema_absorb_flagged=absorb)
        results = detect(stopped, cfg)
        while_stopped = sum(len(r.flagged) for r in results[90:170]) / 80
        after_leaving = sum(len(r.flagged) for r in results[200:240]) / 40
        m = evaluate(stopped, results, tile=cfg.tile)
        print(
            f"ema_absorb_flagged={absorb!s:<5} flagged/frame while stopped {while_stopped:5.2f}"
            f"  after leaving {after_leaving:5.2f}  recall {m.event_recall:.3f}"
            f"  processed {m.processed_fraction:.3f}"
        )

    print("\n== 5. Fixed-overhead cost model at the clean operating point ==")
    m = evaluate(clean, detect(clean, DetectorConfig()), tile=16)
    for overhead in (0.0, 0.05, 0.10, 0.20, 0.30):
        print(f"fixed overhead {overhead:.0%}: speedup {m.speedup(overhead):.2f}x"
              f"  (processed fraction {m.processed_fraction:.3f})")
    print("StreamDelta reports ~6% of pixels changing and x3.2 median throughput;")
    print("solving 1/3.2 = f + (1-f)*p gives the fixed share f their system implies")
    for p in (0.06, 0.15, 0.25):
        print(f"  if processed fraction p={p:.2f}: implied fixed overhead f={(1/3.2 - p) / (1 - p):.3f}")

    print(f"\n(total {time.time() - started:.0f}s)")


if __name__ == "__main__":
    main()
