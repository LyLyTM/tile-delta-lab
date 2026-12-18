"""tile-delta-lab: measuring the change detector in front of a streaming
video model, inspired by StreamDelta (arXiv:2612.28013)."""

from .detector import (
    DetectorConfig,
    FrameResult,
    Metrics,
    detect,
    dilate,
    evaluate,
    tile_grid,
)
from .scene import Frame, MovingObject, SceneConfig, default_objects, render_scene

__version__ = "0.1.0"

__all__ = [
    "DetectorConfig",
    "Frame",
    "FrameResult",
    "Metrics",
    "MovingObject",
    "SceneConfig",
    "default_objects",
    "detect",
    "dilate",
    "evaluate",
    "render_scene",
    "tile_grid",
]
