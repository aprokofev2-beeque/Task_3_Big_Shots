from __future__ import annotations

import logging

from interfero_relief.metrics import (
    ProtrusionHistogram,
    RoughnessMetrics,
    compute_protrusion_histogram,
    compute_roughness,
)
from interfero_relief.preprocess import (
    HeightMap,
    clip_outliers_mad,
    remove_plane_tilt,
    valid_mask,
)

logging.getLogger("interfero_relief").addHandler(logging.NullHandler())

__all__ = [
    "HeightMap",
    "ProtrusionHistogram",
    "RoughnessMetrics",
    "clip_outliers_mad",
    "compute_protrusion_histogram",
    "compute_roughness",
    "remove_plane_tilt",
    "valid_mask",
]