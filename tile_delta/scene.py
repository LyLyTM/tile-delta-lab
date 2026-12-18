"""Synthetic surveillance scenes with known ground truth.

A scene is a static textured background plus a few axis-aligned moving
rectangles ("objects": a person, an insect crossing a trap camera, a boat).
Frames are grayscale ``list[list[int]]`` so the lab needs no dependencies.

Every frame also returns the object boxes, which is the ground truth an
event detector is scored against: an object-frame counts as recalled when
at least one flagged tile intersects the object's box.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass
class MovingObject:
    x: float
    y: float
    w: int
    h: int
    vx: float
    vy: float
    contrast: int  # added to the background value, may be negative
    stop_at: int | None = None  # frame index where the object stops moving
    resume_at: int | None = None  # frame index where it starts again

    def box(self) -> tuple[int, int, int, int]:
        return (int(round(self.x)), int(round(self.y)), self.w, self.h)

    def step(self, width: int, height: int, frame_index: int = 0) -> None:
        if self.stop_at is not None and self.stop_at <= frame_index and (
            self.resume_at is None or frame_index < self.resume_at
        ):
            return
        self.x += self.vx
        self.y += self.vy
        if self.x < 0 or self.x + self.w > width:
            self.vx = -self.vx
            self.x = min(max(self.x, 0.0), width - self.w)
        if self.y < 0 or self.y + self.h > height:
            self.vy = -self.vy
            self.y = min(max(self.y, 0.0), height - self.h)


@dataclass
class SceneConfig:
    width: int = 192
    height: int = 144
    frames: int = 240
    seed: int = 7
    noise_sigma: float = 3.0
    # Global illumination offset added to every pixel, sinusoidal in time
    # (a compressed day cycle / auto-exposure hunting). Peak slope is
    # amplitude * 2*pi / period gray levels per frame.
    illumination_amplitude: float = 0.0
    illumination_period: float = 60.0
    # Camera jitter: each frame is shifted by a random walk step in
    # {-jitter, ..., +jitter} pixels relative to the previous frame.
    jitter: int = 0
    # None means "use default_objects()"; an explicit [] is a static scene.
    objects: list[MovingObject] | None = None


def default_objects() -> list[MovingObject]:
    return [
        MovingObject(x=10, y=20, w=12, h=16, vx=2.6, vy=1.1, contrast=65),
        MovingObject(x=150, y=90, w=10, h=14, vx=-2.0, vy=-1.6, contrast=-55),
        MovingObject(x=80, y=110, w=14, h=10, vx=1.4, vy=-0.8, contrast=50),
    ]


def make_background(width: int, height: int, rng: random.Random) -> list[list[int]]:
    """Static texture: smooth gradient plus fixed per-pixel speckle.

    The speckle is what makes camera jitter expensive for a naive diff:
    shifting a textured background changes almost every pixel a little.
    """
    speckle = [[rng.randint(-18, 18) for _ in range(width)] for _ in range(height)]
    bg = []
    for y in range(height):
        row = []
        for x in range(width):
            base = 105 + int(25 * math.sin(x / 37.0) + 18 * math.cos(y / 29.0))
            row.append(max(0, min(255, base + speckle[y][x])))
        bg.append(row)
    return bg


@dataclass
class Frame:
    pixels: list[list[int]]
    boxes: list[tuple[int, int, int, int]]  # (x, y, w, h) per object


def render_scene(cfg: SceneConfig) -> list[Frame]:
    rng = random.Random(cfg.seed)
    bg = make_background(cfg.width, cfg.height, rng)
    objects = default_objects() if cfg.objects is None else cfg.objects
    # Deep-copy so callers can reuse their config.
    objects = [MovingObject(o.x, o.y, o.w, o.h, o.vx, o.vy, o.contrast, o.stop_at, o.resume_at) for o in objects]
    shift_x = shift_y = 0
    frames: list[Frame] = []
    for t in range(cfg.frames):
        if cfg.jitter:
            shift_x = max(-cfg.jitter, min(cfg.jitter, shift_x + rng.randint(-1, 1)))
            shift_y = max(-cfg.jitter, min(cfg.jitter, shift_y + rng.randint(-1, 1)))
        offset = cfg.illumination_amplitude * math.sin(2 * math.pi * t / cfg.illumination_period)
        pixels = []
        for y in range(cfg.height):
            sy = min(max(y - shift_y, 0), cfg.height - 1)
            row = []
            for x in range(cfg.width):
                sx = min(max(x - shift_x, 0), cfg.width - 1)
                value = bg[sy][sx] + offset
                if cfg.noise_sigma:
                    value += rng.gauss(0.0, cfg.noise_sigma)
                row.append(max(0, min(255, int(round(value)))))
            pixels.append(row)
        boxes = []
        for obj in objects:
            bx, by, bw, bh = obj.box()
            boxes.append((bx, by, bw, bh))
            for y in range(max(0, by), min(cfg.height, by + bh)):
                for x in range(max(0, bx), min(cfg.width, bx + bw)):
                    value = pixels[y][x] + obj.contrast
                    pixels[y][x] = max(0, min(255, value))
        frames.append(Frame(pixels=pixels, boxes=boxes))
        for obj in objects:
            obj.step(cfg.width, cfg.height, t)
    return frames
