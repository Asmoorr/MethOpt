"""Графики ошибок, сходимости и траекторий на функции Букина."""

import matplotlib.pyplot as plt
import numpy as np

from .experiments import OUTPUT_DIR, SUCCESS_THRESHOLD, BenchmarkRow
from .models import LegacyResult
from .problems import BUKIN_MINIMUM, CASES


def plot_bukin(rows: list[BenchmarkRow], traces: dict[str, LegacyResult]) -> None:
    """Сохраняет диаграммы ошибок и траектории улучшений трёх методов."""
    methods = list(traces)
    figure, (errors, convergence) = plt.subplots(
        1, 2, figsize=(10, 4), layout="constrained",
    )
    errors.boxplot(
        [[row["error"] for row in rows
          if row["function"] == "Bukin" and row["method"] == method]
         for method in methods],
        tick_labels=methods,
    )
    errors.axhline(
        SUCCESS_THRESHOLD, color="black", linestyle=":", label="Success threshold",
    )
    errors.set(yscale="log", ylabel="Absolute error")
    errors.legend()
    for method, result in traces.items():
        convergence.plot(range(1, result["nfe"] + 1), result["history"], label=method)
        for switch in result["switches"]:
            convergence.axvline(switch, color="black", linestyle=":")
    convergence.set(yscale="log", xlabel="NFE", ylabel="Best f", title="Bukin, seed 0")
    convergence.legend()
    figure.savefig(OUTPUT_DIR / "convergence.png", dpi=160)
    plt.close(figure)

    figure, panels = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    _, _, (x_bounds, y_bounds), _ = CASES[0]
    x, y = np.meshgrid(np.linspace(*x_bounds, 350), np.linspace(*y_bounds, 350))
    z = 100 * np.sqrt(np.abs(y - 0.01 * x * x)) + 0.01 * np.abs(x + 10)
    for panel, method in zip(panels, methods):
        panel.contour(x, y, z, levels=18, colors="0.75", linewidths=0.6)
        _, tx, ty = np.asarray(traces[method]["trajectory"]).T
        panel.plot(tx, ty, ".-", markersize=2, linewidth=0.8)
        panel.scatter(*BUKIN_MINIMUM, marker="*", color="black", label="Global minimum")
        panel.set(title=method, xlabel="x", ylabel="y", xlim=x_bounds, ylim=y_bounds)
    panels[0].legend()
    figure.savefig(OUTPUT_DIR / "trajectories.png", dpi=160)
    plt.close(figure)
