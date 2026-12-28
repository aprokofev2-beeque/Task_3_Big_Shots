from __future__ import annotations

from pathlib import Path

import numpy as np

from interfero_relief.io import (
    load_height_map,
    write_histogram_csv,
    write_summary_json,
)
from interfero_relief.metrics import (
    compute_protrusion_histogram,
    compute_roughness,
)
from interfero_relief.plotting import plot_protrusion_histogram
from interfero_relief.preprocess import (
    HeightMap,
    clip_outliers_mad,
    remove_plane_tilt,
    valid_mask,
)


def make_synthetic_height_map(
    shape: tuple[int, int] = (128, 128), seed: int = 42
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]]
    plane = 0.01 * x + 0.02 * y
    roughness = rng.normal(0.0, 0.5, size=shape)
    return plane + roughness


def main() -> None:
    workdir = Path("demo_batch_output")
    input_dir = workdir / "inputs"
    output_dir = workdir / "results"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Создаём два синтетических файла
    for i in range(2):
        heights = make_synthetic_height_map(seed=42 + i)
        np.save(input_dir / f"sample_{i}.npy", heights)

    # 2. Пакетная обработка
    for path in sorted(input_dir.glob("*.npy")):
        hmap = load_height_map(path, pixel_size_um=0.5)
        cleaned = remove_plane_tilt(hmap)
        cleaned = clip_outliers_mad(cleaned, sigma_thresh=6.0)

        roughness = compute_roughness(cleaned)

        mask = valid_mask(cleaned)
        vals = cleaned.heights[mask]
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        if vmin == vmax:
            delta = 0.5 if vmin == 0.0 else abs(vmin) * 1e-6
            bin_edges = np.linspace(vmin - delta, vmax + delta, 26)
        else:
            bin_edges = np.linspace(vmin, vmax, 26)

        histogram = compute_protrusion_histogram(cleaned, bin_edges)

        stem = path.stem
        write_summary_json(output_dir / f"{stem}_summary.json", roughness, histogram)
        write_histogram_csv(output_dir / f"{stem}_histogram.csv", histogram)
        plot_protrusion_histogram(
            histogram,
            output_dir / f"{stem}_histogram.png",
            title=f"Синтетический пример: {path.name}",
        )
        print(f"Обработан {path.name}: Ra={roughness.ra:.3f} мкм")

    print(f"Результаты сохранены в {output_dir}")


if __name__ == "__main__":
    main()