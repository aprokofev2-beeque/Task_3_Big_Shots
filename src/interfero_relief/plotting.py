from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from interfero_relief.metrics import ProtrusionHistogram


def plot_protrusion_histogram(
    histogram: ProtrusionHistogram,
    output_path: Path,
    *,
    title: str = "Гистограмма выступов",
    xlabel: str = "Высота, мкм",
    ylabel: str = "Частота",
    dpi: int = 150,
) -> None:
    """Строит и сохраняет гистограмму выступов в PNG.

    Не вызывает plt.show(), поэтому безопасна для пакетного режима и CI.
    """
    bin_edges = np.asarray(histogram.bin_edges, dtype=np.float64)
    counts = np.asarray(histogram.counts, dtype=np.float64)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_widths = np.diff(bin_edges)

    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.bar(
        bin_centers,
        counts,
        width=bin_widths,
        align="center",
        color="#4C72B0",
        edgecolor="black",
        linewidth=0.8,
        alpha=0.85,
    )

    if histogram.modal_interval is not None:
        left, right = histogram.modal_interval
        ax.axvspan(left, right, color="orange", alpha=0.18, label="Модальный интервал")
        ax.legend(loc="upper right", fontsize=9)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)