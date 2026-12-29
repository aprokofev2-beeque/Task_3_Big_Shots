from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from interfero_relief.preprocess import HeightMap, valid_mask


@dataclass(frozen=True)
class RoughnessMetrics:
    """Базовые параметры шероховатости в единицах карты высот (например, мкм)."""

    ra: float
    rq: float
    rz: float
    peak_to_valley: float
    valid_count: int


@dataclass(frozen=True)
class ProtrusionHistogram:
    """Гистограмма выступов по заданным интервалам высот."""

    bin_edges: NDArray[np.float64]
    counts: NDArray[np.int64]
    modal_interval: tuple[float, float] | None
    modal_count: int


def compute_roughness(height_map: HeightMap, zero_mean: bool = True) -> RoughnessMetrics:
    """Вычисляет Ra, Rq, Rz и размах по валидным точкам карты высот.

    Допущения:
        - При ``zero_mean=True`` метрики считаются по центрированным значениям
          (вычитается среднее по валидным пикселям).
        - ``rz`` вычисляется как разность средних по 5% наибольших пиков и 5%
          наименьших впадин (минимум по 1 точке на край).
        - ``peak_to_valley`` — разность максимума и минимума в выбранном представлении.
    """
    mask = valid_mask(height_map)
    vals = height_map.heights[mask]
    if vals.size == 0:
        raise ValueError("Карта высот не содержит валидных значений")

    centered = vals - float(np.mean(vals)) if zero_mean else vals
    ra = float(np.mean(np.abs(centered)))
    rq = float(np.sqrt(np.mean(centered**2)))

    k = max(1, int(np.ceil(0.05 * centered.size)))
    sorted_vals = np.sort(centered)
    mean_peaks = float(np.mean(sorted_vals[-k:]))
    mean_valleys = float(np.mean(sorted_vals[:k]))
    rz = mean_peaks - mean_valleys
    peak_to_valley = float(sorted_vals[-1] - sorted_vals[0])

    return RoughnessMetrics(
        ra=ra,
        rq=rq,
        rz=rz,
        peak_to_valley=peak_to_valley,
        valid_count=int(vals.size),
    )


def compute_protrusion_histogram(
    height_map: HeightMap,
    bin_edges: ArrayLike,
    min_height: float | None = None,
) -> ProtrusionHistogram:
    """Строит гистограмму выступов по конечным возрастающим границам интервалов.

    Допущения:
        - Сначала отбираются валидные пиксели, затем (при заданном ``min_height``)
          оставляются значения ``>= min_height``.
        - При равенстве максимальных частот в нескольких интервалах
          ``modal_interval`` указывает на первый по индексу интервал.
        - Если после фильтрации нет попаданий в интервалы, ``modal_interval=None``
          и ``modal_count=0``.
    """
    edges = np.asarray(bin_edges, dtype=np.float64)
    if (
        edges.ndim != 1
        or edges.size < 2
        or not np.all(np.isfinite(edges))
        or not np.all(np.diff(edges) > 0)
    ):
        raise ValueError(
            "bin_edges должен быть строго возрастающим конечным одномерным массивом длины >= 2"
        )

    mask = valid_mask(height_map)
    vals = height_map.heights[mask]
    if min_height is not None:
        vals = vals[vals >= min_height]

    counts, _ = np.histogram(vals, bins=edges)
    counts_i64 = counts.astype(np.int64)

    if counts_i64.size == 0 or int(np.max(counts_i64)) == 0:
        return ProtrusionHistogram(
            bin_edges=edges,
            counts=counts_i64,
            modal_interval=None,
            modal_count=0,
        )

    idx = int(np.argmax(counts_i64))
    return ProtrusionHistogram(
        bin_edges=edges,
        counts=counts_i64,
        modal_interval=(float(edges[idx]), float(edges[idx + 1])),
        modal_count=int(counts_i64[idx]),
    )
