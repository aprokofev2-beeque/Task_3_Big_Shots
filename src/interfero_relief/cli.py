from __future__ import annotations

import argparse
import sys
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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="interfero-relief",
        description="Пакетный анализ интерферограмм и рельефа поверхности.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # analyze
    p_analyze = sub.add_parser("analyze", help="Анализ одного файла карты высот.")
    p_analyze.add_argument("input", type=Path, help="Входной .npy или .csv файл.")
    p_analyze.add_argument(
        "--pixel-size-um", type=float, required=True, help="Размер пикселя в мкм."
    )
    p_analyze.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Каталог для результатов.",
    )
    p_analyze.add_argument(
        "--sigma-thresh",
        type=float,
        default=6.0,
        help="Порог MAD (sigma_thresh) для отсечения выбросов.",
    )
    p_analyze.add_argument(
        "--bins", type=int, default=30, help="Число интервалов гистограммы."
    )

    # batch
    p_batch = sub.add_parser(
        "batch", help="Пакетная обработка всех .npy/.csv в каталоге."
    )
    p_batch.add_argument(
        "input_dir",
        type=Path,
        metavar="input-dir",
        help="Каталог с входными файлами.",
    )
    p_batch.add_argument("--pixel-size-um", type=float, required=True)
    p_batch.add_argument("--output-dir", type=Path, default=Path("results"))
    p_batch.add_argument("--sigma-thresh", type=float, default=6.0)
    p_batch.add_argument("--bins", type=int, default=30)
    p_batch.add_argument(
        "--plot",
        action="store_true",
        help="Строить гистограммы PNG для каждого файла.",
    )

    # plot
    p_plot = sub.add_parser("plot", help="Построить гистограмму по одному файлу.")
    p_plot.add_argument("input", type=Path)
    p_plot.add_argument("--pixel-size-um", type=float, required=True)
    p_plot.add_argument(
        "--output", type=Path, required=True, help="Путь для сохранения PNG."
    )
    p_plot.add_argument("--sigma-thresh", type=float, default=6.0)
    p_plot.add_argument("--bins", type=int, default=30)

    return parser


def _make_bin_edges(height_map: HeightMap, bins: int) -> np.ndarray:
    """Строит строго возрастающие bin_edges по валидным значениям карты."""
    if bins < 1:
        raise ValueError("bins должен быть >= 1")
    mask = valid_mask(height_map)
    vals = height_map.heights[mask]
    if vals.size == 0:
        raise ValueError("Нет валидных значений для построения гистограммы")
    vmin = float(np.min(vals))
    vmax = float(np.max(vals))
    if vmin == vmax:
        # Константная карта: делаем маленький интервал вокруг значения
        delta = 0.5 if vmin == 0.0 else abs(vmin) * 1e-6
        return np.linspace(vmin - delta, vmax + delta, bins + 1, dtype=np.float64)
    return np.linspace(vmin, vmax, bins + 1, dtype=np.float64)


def _preprocess(height_map: HeightMap, sigma_thresh: float) -> HeightMap:
    cleaned = remove_plane_tilt(height_map)
    cleaned = clip_outliers_mad(cleaned, sigma_thresh=sigma_thresh)
    return cleaned


def _analyze_file(
    path: Path,
    pixel_size_um: float,
    output_dir: Path,
    sigma_thresh: float,
    bins: int,
    make_plot: bool,
    plot_output: Path | None = None,
) -> None:
    height_map = load_height_map(path, pixel_size_um)
    cleaned = _preprocess(height_map, sigma_thresh)

    roughness = compute_roughness(cleaned)
    bin_edges = _make_bin_edges(cleaned, bins)
    histogram = compute_protrusion_histogram(cleaned, bin_edges)

    stem = path.stem
    write_summary_json(output_dir / f"{stem}_summary.json", roughness, histogram)
    write_histogram_csv(output_dir / f"{stem}_histogram.csv", histogram)

    if make_plot:
        png_path = (
            plot_output
            if plot_output is not None
            else output_dir / f"{stem}_histogram.png"
        )
        plot_protrusion_histogram(
            histogram,
            png_path,
            title=f"Гистограмма выступов: {path.name}",
        )

    print(
        f"[OK] {path.name}: Ra={roughness.ra:.3f} мкм, "
        f"Rq={roughness.rq:.3f} мкм, Rz={roughness.rz:.3f} мкм"
    )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        _analyze_file(
            args.input,
            args.pixel_size_um,
            args.output_dir,
            args.sigma_thresh,
            args.bins,
            make_plot=False,
        )
        return 0

    if args.command == "plot":
        _analyze_file(
            args.input,
            args.pixel_size_um,
            args.output.parent,
            args.sigma_thresh,
            args.bins,
            make_plot=True,
            plot_output=args.output,
        )
        return 0

    if args.command == "batch":
        input_dir: Path = args.input_dir
        files = sorted(
            p
            for p in input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".npy", ".csv"}
        )
        if not files:
            print(
                f"[WARN] В каталоге {input_dir} не найдено .npy/.csv файлов.",
                file=sys.stderr,
            )
            return 1

        for path in files:
            _analyze_file(
                path,
                args.pixel_size_um,
                args.output_dir,
                args.sigma_thresh,
                args.bins,
                make_plot=args.plot,
            )
        return 0

    parser.error(f"Неизвестная команда: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())