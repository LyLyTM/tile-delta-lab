"""Tile-diff change detectors: the pixel-space front end of StreamDelta.

StreamDelta (arXiv:2612.28013) makes a streaming video LLM's per-frame cost
proportional to visual change: a pixel-space detector finds changed regions
and only those tokens are re-encoded. This module implements that detector
stage in isolation so its operating curve -- processed-tile fraction versus
event recall -- can be measured without a GPU or a model.

Three reference strategies, because *what you diff against* decides which
real-world nuisance breaks you:

- ``prev``    diff against the previous frame. Cheap, but a slow object
              changes too little per frame and is missed.
- ``median``  previous-frame diff after subtracting the median pixel
              difference, which cancels global illumination drift.
- ``ema``     diff against an exponential-moving-average background that
              only absorbs tiles currently judged unchanged. Catches slow
              objects, but a stopped object is eventually absorbed and
              leaves a "ghost" when it moves again.

A tile is flagged when its mean absolute difference exceeds a threshold.
Flagged tiles are then dilated by a halo (the encoder still needs context
around a change), and the dilated set is what would be re-encoded.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from .scene import Frame

STRATEGIES = ("prev", "median", "ema")


@dataclass
class DetectorConfig:
    tile: int = 16
    threshold: float = 4.5  # mean absolute difference per tile, gray levels
    halo: int = 1  # dilation radius in tiles around each flagged tile
    strategy: str = "median"
    ema_alpha: float = 0.05  # background absorption rate for unchanged tiles
    # If True, flagged tiles are also absorbed into the EMA background: a
    # stopped object stops costing tiles after ~1/alpha frames, but leaves
    # a ghost (false change) when it finally moves away.
    ema_absorb_flagged: bool = False

    def validate(self) -> None:
        if self.tile <= 0:
            raise ValueError("tile must be positive")
        if self.threshold < 0:
            raise ValueError("threshold must be >= 0")
        if self.halo < 0:
            raise ValueError("halo must be >= 0")
        if self.strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        if not 0.0 < self.ema_alpha <= 1.0:
            raise ValueError("ema_alpha must be in (0, 1]")


def tile_grid(width: int, height: int, tile: int) -> tuple[int, int]:
    """(cols, rows) of the tile grid; edge tiles may be smaller."""
    return (-(-width // tile), -(-height // tile))


def dilate(flagged: set[tuple[int, int]], cols: int, rows: int, halo: int) -> set[tuple[int, int]]:
    if halo == 0:
        return set(flagged)
    out: set[tuple[int, int]] = set()
    for cx, cy in flagged:
        for dy in range(-halo, halo + 1):
            for dx in range(-halo, halo + 1):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < cols and 0 <= ny < rows:
                    out.add((nx, ny))
    return out


def _tile_mean_abs_diff(
    cur: list[list[float]] | list[list[int]],
    ref: list[list[float]] | list[list[int]],
    tile: int,
    offset: float,
) -> dict[tuple[int, int], float]:
    height = len(cur)
    width = len(cur[0])
    cols, rows = tile_grid(width, height, tile)
    scores: dict[tuple[int, int], float] = {}
    for ty in range(rows):
        y0, y1 = ty * tile, min(height, (ty + 1) * tile)
        for tx in range(cols):
            x0, x1 = tx * tile, min(width, (tx + 1) * tile)
            total = 0.0
            for y in range(y0, y1):
                cur_row, ref_row = cur[y], ref[y]
                for x in range(x0, x1):
                    total += abs(cur_row[x] - ref_row[x] - offset)
            scores[(tx, ty)] = total / ((x1 - x0) * (y1 - y0))
    return scores


def _median_offset(cur: list[list[int]], ref: list[list[int]]) -> float:
    """Median per-pixel difference, sampled on a stride for speed."""
    diffs = []
    for y in range(0, len(cur), 4):
        cur_row, ref_row = cur[y], ref[y]
        for x in range(0, len(cur_row), 4):
            diffs.append(cur_row[x] - ref_row[x])
    return float(statistics.median(diffs))


@dataclass
class FrameResult:
    flagged: set[tuple[int, int]]  # tiles over threshold, before halo
    processed: set[tuple[int, int]]  # flagged + halo: what gets re-encoded
    cols: int
    rows: int

    @property
    def processed_fraction(self) -> float:
        return len(self.processed) / (self.cols * self.rows)


def detect(frames: list[Frame], cfg: DetectorConfig) -> list[FrameResult]:
    """Run the detector over a frame sequence.

    The first frame has no reference and is reported as fully processed
    (a real system must encode it whole to seed the cache).
    """
    cfg.validate()
    if not frames:
        return []
    height = len(frames[0].pixels)
    width = len(frames[0].pixels[0])
    cols, rows = tile_grid(width, height, cfg.tile)
    background: list[list[float]] = [[float(v) for v in row] for row in frames[0].pixels]
    results = [
        FrameResult(
            flagged={(x, y) for x in range(cols) for y in range(rows)},
            processed={(x, y) for x in range(cols) for y in range(rows)},
            cols=cols,
            rows=rows,
        )
    ]
    for t in range(1, len(frames)):
        cur = frames[t].pixels
        if cfg.strategy == "ema":
            ref: list[list[float]] | list[list[int]] = background
            offset = 0.0
        else:
            ref = frames[t - 1].pixels
            offset = _median_offset(cur, ref) if cfg.strategy == "median" else 0.0
        scores = _tile_mean_abs_diff(cur, ref, cfg.tile, offset)
        flagged = {tile for tile, score in scores.items() if score > cfg.threshold}
        processed = dilate(flagged, cols, rows, cfg.halo)
        results.append(FrameResult(flagged=flagged, processed=processed, cols=cols, rows=rows))
        if cfg.strategy == "ema":
            alpha = cfg.ema_alpha
            for ty in range(rows):
                y0, y1 = ty * cfg.tile, min(height, (ty + 1) * cfg.tile)
                for tx in range(cols):
                    if (tx, ty) in flagged and not cfg.ema_absorb_flagged:
                        continue  # never absorb a tile that looks like an event
                    x0, x1 = tx * cfg.tile, min(width, (tx + 1) * cfg.tile)
                    for y in range(y0, y1):
                        bg_row, cur_row = background[y], cur[y]
                        for x in range(x0, x1):
                            bg_row[x] += alpha * (cur_row[x] - bg_row[x])
    return results


@dataclass
class Metrics:
    processed_fraction: float  # mean over frames after the first
    flagged_fraction: float
    event_recall: float  # object-frames with >=1 flagged tile on the object
    object_frames: int
    false_tiles_per_frame: float  # flagged tiles touching no object

    def speedup(self, fixed_overhead: float = 0.10) -> float:
        """Cost model: a fixed per-frame share plus per-tile re-encoding.

        ``fixed_overhead`` is the fraction of full-frame cost that does not
        shrink with change (detector, scheduling, LM decode). StreamDelta's
        reported x3.2 median throughput at ~6% changed pixels implies a
        substantial fixed share; this makes that trade-off explicit.
        """
        if not 0.0 <= fixed_overhead < 1.0:
            raise ValueError("fixed_overhead must be in [0, 1)")
        cost = fixed_overhead + (1.0 - fixed_overhead) * self.processed_fraction
        return 1.0 / cost


def _tiles_touching(box: tuple[int, int, int, int], tile: int, cols: int, rows: int) -> set[tuple[int, int]]:
    x, y, w, h = box
    out = set()
    for ty in range(max(0, y // tile), min(rows, (y + h - 1) // tile + 1)):
        for tx in range(max(0, x // tile), min(cols, (x + w - 1) // tile + 1)):
            out.add((tx, ty))
    return out


def evaluate(frames: list[Frame], results: list[FrameResult], tile: int) -> Metrics:
    if len(frames) != len(results):
        raise ValueError("frames and results must align")
    if len(frames) < 2:
        raise ValueError("need at least 2 frames")
    processed = flagged = false_tiles = 0.0
    recalled = object_frames = 0
    for frame, result in zip(frames[1:], results[1:]):
        total = result.cols * result.rows
        processed += len(result.processed) / total
        flagged += len(result.flagged) / total
        touched: set[tuple[int, int]] = set()
        for box in frame.boxes:
            object_tiles = _tiles_touching(box, tile, result.cols, result.rows)
            touched |= object_tiles
            object_frames += 1
            if result.flagged & object_tiles:
                recalled += 1
        false_tiles += len(result.flagged - touched)
    n = len(frames) - 1
    return Metrics(
        processed_fraction=processed / n,
        flagged_fraction=flagged / n,
        event_recall=recalled / object_frames if object_frames else 1.0,
        object_frames=object_frames,
        false_tiles_per_frame=false_tiles / n,
    )
