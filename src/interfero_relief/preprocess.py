from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class HeightMap:
    """Карта высот интерферометра с явными единицами измерения.

    Атрибуты:
        heights: Двумерный массив высот (обычно в мкм), приводится к ``float64``.
        pixel_size_um: Шаг сетки по осям X и Y в мкм/пиксель (строго положительное конечное число).
        mask: Необязательная булева маска исключённых пикселей (``True`` — пиксель невалиден).
    """

    heights: NDArray[np.float64]
    pixel_size_um: float
    mask: NDArray[np.bool_] | None = None

    def __post_init__(self) -> None:
        arr = np.asarray(self.heights, dtype=np.float64)
        if arr.ndim != 2 or arr.size == 0:
            raise ValueError("heights должна быть непустым двумерным массивом")
        if self.pixel_size_um <= 0 or not np.isfinite(self.pixel_size_um):
            raise ValueError("pixel_size_um должен быть положительным конечным числом")
        if self.mask is not None:
            m = np.asarray(self.mask, dtype=bool)
            if m.shape != arr.shape:
                raise ValueError("mask должна совпадать по форме с heights")
            object.__setattr__(self, "mask", m)
        object.__setattr__(self, "heights", arr)


def valid_mask(height_map: HeightMap) -> NDArray[np.bool_]:
    """Возвращает маску корректных (конечных и не замаскированных) пикселей."""
    finite = np.isfinite(height_map.heights)
    if height_map.mask is None:
        return finite
    return finite & (~height_map.mask)


def remove_plane_tilt(height_map: HeightMap) -> HeightMap:
    """Удаляет наклон поверхности методом наименьших квадратов (плоскость z = ax + by + c).

    Плоскость подгоняется по валидным точкам (конечным и с ``mask == False``).
    Вычитание выполняется во всех конечных точках ``heights``; ``NaN`` и маска
    сохраняются без изменений.
    """
    z = height_map.heights
    mask = valid_mask(height_map)
    if np.count_nonzero(mask) < 3:
        raise ValueError("Недостаточно валидных точек для выравнивания плоскости")

    ny, nx = z.shape
    y_idx, x_idx = np.mgrid[0:ny, 0:nx]
    x_v = x_idx[mask].astype(np.float64)
    y_v = y_idx[mask].astype(np.float64)
    z_v = z[mask]

    design = np.column_stack([x_v, y_v, np.ones_like(x_v)])
    coef, _, _, _ = np.linalg.lstsq(design, z_v, rcond=None)
    plane = coef[0] * x_idx + coef[1] * y_idx + coef[2]

    cleaned = np.where(np.isfinite(z), z - plane, np.nan)
    return HeightMap(heights=cleaned, pixel_size_um=height_map.pixel_size_um, mask=height_map.mask)


def clip_outliers_mad(height_map: HeightMap, sigma_thresh: float = 6.0) -> HeightMap:
    """Помечает в маске резкие выбросы по критерию MAD (не меняя исходные z).

    Если медианное абсолютное отклонение (MAD) равно нулю (например, для
    константной карты), выбросы не помечаются и возвращается исходный объект.
    """
    if sigma_thresh <= 0:
        raise ValueError("sigma_thresh должен быть положительным")

    z = height_map.heights
    base_valid = valid_mask(height_map)
    vals = z[base_valid]
    if vals.size == 0:
        raise ValueError("Нет валидных значений для поиска выбросов")

    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    if mad == 0.0:
        return height_map

    robust_sigma = 1.4826 * mad
    outliers = np.isfinite(z) & (np.abs(z - med) > sigma_thresh * robust_sigma)
    combined_mask = (~base_valid) | outliers
    return HeightMap(heights=z.copy(), pixel_size_um=height_map.pixel_size_um, mask=combined_mask)
