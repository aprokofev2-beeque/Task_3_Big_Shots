import numpy as np
import pytest

from interfero_relief.metrics import compute_protrusion_histogram, compute_roughness
from interfero_relief.preprocess import HeightMap


def test_flat_surface_zero_roughness() -> None:
    hm = HeightMap(heights=np.full((16, 16), 5.0), pixel_size_um=1.0)
    m = compute_roughness(hm)
    assert m.ra == pytest.approx(0.0)
    assert m.rq == pytest.approx(0.0)
    assert m.rz == pytest.approx(0.0)
    assert m.peak_to_valley == pytest.approx(0.0)
    assert m.valid_count == 256


def test_sinusoid_rq_matches_theory() -> None:
    amp = 3.0
    x = np.linspace(0.0, 4.0 * np.pi, 4000, endpoint=False)
    z = np.tile(amp * np.sin(x), (4, 1))
    hm = HeightMap(heights=z, pixel_size_um=0.5)

    m = compute_roughness(hm, zero_mean=False)
    assert m.rq == pytest.approx(amp / np.sqrt(2.0), rel=1e-2)


def test_protrusion_histogram_modal_bin() -> None:
    vals = np.array([3.2, 3.8, 4.1, 13.0, 14.2, 14.9, 18.0]).reshape(1, -1)
    hm = HeightMap(heights=vals, pixel_size_um=1.0)

    hist = compute_protrusion_histogram(hm, bin_edges=[0.0, 5.0, 12.5, 15.0, 20.0], min_height=2.0)
    assert hist.counts.tolist() == [3, 1, 3, 1]
    assert hist.modal_interval == (0.0, 5.0) or hist.modal_count == 3
