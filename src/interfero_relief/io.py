from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from interfero_relief.metrics import ProtrusionHistogram, RoughnessMetrics
from interfero_relief.preprocess import HeightMap


def load_height_map(path: Path, pixel_size_um: float) -> HeightMap:
    """Загружает карту высот из .npy или .csv в HeightMap."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        heights = np.load(path)
    elif suffix == ".csv":
        heights = np.loadtxt(path, delimiter=",")
    else:
        raise ValueError(f"Неподдерживаемый формат файла: {path.suffix}")
    return HeightMap(heights=heights, pixel_size_um=pixel_size_um)


def write_summary_json(
    path: Path,
    roughness: RoughnessMetrics,
    histogram: ProtrusionHistogram,
) -> None:
    """Сохраняет метрики шероховатости и данные гистограммы в JSON."""
    payload = {
        "roughness": {
            "ra": roughness.ra,
            "rq": roughness.rq,
            "rz": roughness.rz,
            "peak_to_valley": roughness.peak_to_valley,
            "valid_count": roughness.valid_count,
        },
        "histogram": {
            "bin_edges": histogram.bin_edges.tolist(),
            "counts": histogram.counts.tolist(),
            "modal_interval": (
                list(histogram.modal_interval)
                if histogram.modal_interval is not None
                else None
            ),
            "modal_count": histogram.modal_count,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_histogram_csv(path: Path, histogram: ProtrusionHistogram) -> None:
    """Сохраняет таблицу интервалов гистограммы в CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["bin_left", "bin_right", "count"])
        for i, count in enumerate(histogram.counts):
            writer.writerow(
                [float(histogram.bin_edges[i]), float(histogram.bin_edges[i + 1]), int(count)]
            )