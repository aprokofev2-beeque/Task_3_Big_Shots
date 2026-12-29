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
    assert m.ra == pytest.approx(2.0 * amp / np.pi, rel=1e-2)
    assert m.valid_count == z.size


def test_protrusion_histogram_modal_bin() -> None:
    vals = np.array([3.2, 3.8, 4.1, 13.0, 14.2, 14.9, 18.0]).reshape(1, -1)
    hm = HeightMap(heights=vals, pixel_size_um=1.0)
    edges = [0.0, 5.0, 12.5, 15.0, 20.0]

    hist = compute_protrusion_histogram(hm, bin_edges=edges, min_height=2.0)
    assert hist.bin_edges.tolist() == edges
    assert hist.counts.tolist() == [3, 0, 3, 1]
    assert hist.modal_interval == (0.0, 5.0)
    assert hist.modal_count == 3


def test_protrusion_histogram_empty_after_min_height() -> None:
    hm = HeightMap(heights=np.array([[0.1, 0.5, 1.0]]), pixel_size_um=1.0)
    edges = [0.0, 5.0, 10.0]

    hist = compute_protrusion_histogram(hm, bin_edges=edges, min_height=5.0)
    assert hist.counts.tolist() == [0, 0]
    assert hist.modal_interval is None
    assert hist.modal_count == 0


def test_roughness_all_masked_raises() -> None:
    heights = np.ones((2, 2), dtype=np.float64)
    mask = np.ones((2, 2), dtype=bool)
    hm = HeightMap(heights=heights, pixel_size_um=1.0, mask=mask)

    with pytest.raises(ValueError):
        compute_roughness(hm)


@pytest.mark.parametrize("bad_edges", [[0.0], [5.0, 2.0], [0.0, 5.0, np.inf]])
def test_protrusion_histogram_invalid_edges_raises(bad_edges: list[float]) -> None:
    hm = HeightMap(heights=np.ones((2, 2), dtype=np.float64), pixel_size_um=1.0)

    with pytest.raises(ValueError):
        compute_protrusion_histogram(hm, bin_edges=bad_edges)
