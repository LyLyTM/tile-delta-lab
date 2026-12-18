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
from .trace_events import (
    DecodeConfig,
    Event,
    EventMetrics,
    StreamConfig,
    Track,
    decode_anchor_only,
    decode_rescue,
    decode_threshold,
    evaluate_events,
    generate_stream,
    link_anchors,
)

__version__ = "0.2.0"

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
    "DecodeConfig",
    "Event",
    "EventMetrics",
    "StreamConfig",
    "Track",
    "decode_anchor_only",
    "decode_rescue",
    "decode_threshold",
    "evaluate_events",
    "generate_stream",
    "link_anchors",
]
