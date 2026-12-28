import numpy as np
import pytest

from interfero_relief.preprocess import HeightMap, clip_outliers_mad, remove_plane_tilt


def test_remove_plane_tilt_exact_recovery() -> None:
    y, x = np.mgrid[0:30, 0:40]
    tilt = 1.5 * x - 0.7 * y + 12.0
    hm = HeightMap(heights=tilt, pixel_size_um=0.5)

    cleaned = remove_plane_tilt(hm)
    assert np.allclose(cleaned.heights, 0.0, atol=1e-12)


def test_remove_plane_tilt_ignores_nan_and_mask() -> None:
    y, x = np.mgrid[0:20, 0:20]
    tilt = 0.4 * x + 0.1 * y + 3.0
    tilt[5, 5] = np.nan
    mask = np.zeros_like(tilt, dtype=bool)
    mask[10:12, 10:12] = True

    hm = HeightMap(heights=tilt, pixel_size_um=1.0, mask=mask)
    cleaned = remove_plane_tilt(hm)

    valid = np.isfinite(tilt) & (~mask)
    assert np.allclose(cleaned.heights[valid], 0.0, atol=1e-12)
    assert np.isnan(cleaned.heights[5, 5])


def test_clip_outliers_mad_marks_spike() -> None:
    rng = np.random.default_rng(42)
    z = rng.normal(loc=0.0, scale=0.2, size=(32, 32))
    z[16, 16] = 50.0

    hm = HeightMap(heights=z, pixel_size_um=0.25)
    res = clip_outliers_mad(hm, sigma_thresh=6.0)
    assert res.mask is not None
    assert res.mask[16, 16] is np.True_


def test_invalid_height_map_raises() -> None:
    with pytest.raises(ValueError):
        HeightMap(heights=np.zeros((10,)), pixel_size_um=1.0)
    with pytest.raises(ValueError):
        HeightMap(heights=np.zeros((2, 2)), pixel_size_um=-0.1)
