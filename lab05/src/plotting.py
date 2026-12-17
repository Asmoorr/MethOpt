"""Графики ошибок, сходимости и траекторий на функции Букина."""

import matplotlib.pyplot as plt
import numpy as np

from .experiments import OUTPUT_DIR, SUCCESS_THRESHOLD, BenchmarkRow
from .models import LegacyResult
from .problems import BUKIN_MINIMUM, CASES

STYLES = {
    "hybrid": ("Гибрид v4", "#0072B2", "-"),
    "DE": ("DE", "#41464D", "--"),
    "NM": ("NM", "#686E76", ":"),
}


def save(figure, name):
    for extension in ("svg", "png"):
        figure.savefig(OUTPUT_DIR / f"{name}.{extension}", dpi=400)
    plt.close(figure)


@plt.rc_context({"font.family": "Arial", "font.size": 8, "svg.fonttype": "none",
                 "axes.spines.top": False, "axes.spines.right": False,
                 "axes.linewidth": 0.6, "lines.linewidth": 1.1})
def plot_bukin(rows: list[BenchmarkRow], traces: dict[str, LegacyResult]) -> None:
    """Показывает выборку из 30 запусков и динамику при seed = 0."""
    figure, (errors, curve) = plt.subplots(
        1, 2, figsize=(7, 2.65), width_ratios=(1, 1.8), layout="constrained",
    )
    jitter = np.random.default_rng(0)
    for index, (method, (label, color, style)) in enumerate(STYLES.items(), 1):
        values = [r["error"] for r in rows if r["function"] == "Bukin" and r["method"] == method]
        offsets = jitter.permutation(np.linspace(-0.17, 0.17, len(values)))
        errors.scatter(index + offsets, values, s=6, color=color, alpha=0.5, linewidths=0)
        errors.hlines(np.median(values), index - 0.23, index + 0.23, color=color, lw=1.3)
        history = traces[method]["history"]
        curve.step(range(1, len(history) + 1), history, where="post",
                   label=label, color=color, linestyle=style)
    errors.set_xticks([1, 2, 3], ["v4", "DE", "NM"])
    errors.set_ylabel("Абсолютная ошибка")
    switch = traces["hybrid"]["switches"][0]
    curve.axvline(switch, color="#787E86", lw=0.7, ls=":")
    curve.annotate("Начало локального поиска", (switch, 0.95),
                   xycoords=("data", "axes fraction"), xytext=(4, 0),
                   textcoords="offset points", color="#41464D", va="center")
    best_positive = min(value for trace in traces.values() for value in trace["history"] if value > 0)
    curve.set(xlabel="Число вычислений функции (NFE)", ylabel=r"Лучшее значение $f$",
              xlim=(0, max(trace["nfe"] for trace in traces.values())),
              ylim=(min(1e-8, best_positive / 2), 1e4))
    curve.legend(loc="lower left", frameon=False)
    for panel, title in zip((errors, curve), ("a   Ошибки за 30 запусков", "b   Сходимость при seed = 0")):
        panel.set_yscale("log")
        panel.set_title(title, loc="left", fontsize=8, weight="bold")
        panel.axhline(SUCCESS_THRESHOLD, color="#787E86", ls="--", lw=0.65, zorder=0)
    save(figure, "convergence")

    figure, panel = plt.subplots(figsize=(6, 2.8), layout="constrained")
    panel.boxplot([
        [r["error"] for r in rows if r["function"] == "Bukin" and r["method"] == method]
        for method in STYLES
    ], tick_labels=[style[0] for style in STYLES.values()])
    panel.set(yscale="log", ylabel="Абсолютная ошибка")
    panel.axhline(SUCCESS_THRESHOLD, color="#787E86", lw=0.65, ls="--")
    figure.savefig(OUTPUT_DIR.parent.parent / "report" / "errors-boxplot.svg")
    plt.close(figure)

    figure, panels = plt.subplots(1, 3, figsize=(7, 2.25), layout="constrained")
    _, _, (xb, yb), _ = CASES[0]
    x, y = np.meshgrid(np.linspace(*xb, 350), np.linspace(*yb, 350))
    z = 100 * np.sqrt(np.abs(y - 0.01 * x * x)) + 0.01 * np.abs(x + 10)
    for letter, panel, method in zip("abc", panels, STYLES):
        label, color, _ = STYLES[method]
        panel.contour(x, y, z, levels=7, colors="#D4D7DB", linewidths=0.45)
        panel.plot(x[0], 0.01 * x[0] ** 2, color="#787E86", lw=0.65, ls="--")
        _, tx, ty = np.asarray(traces[method]["trajectory"]).T
        panel.plot(tx, ty, color=color, lw=0.85)
        panel.scatter(tx[0], ty[0], marker="s", color=color, s=12, zorder=3)
        endpoint = (tx[-1], ty[-1])
        if np.linalg.norm(np.subtract(endpoint, BUKIN_MINIMUM)) < 0.1:
            panel.annotate("Конец", endpoint, xytext=(7, -15), textcoords="offset points",
                           color=color, arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6})
        else:
            panel.scatter(*endpoint, marker="D", color=color, s=15, zorder=3)
        panel.scatter(*BUKIN_MINIMUM, marker="*", color="black", s=28, zorder=4)
        panel.set(xlabel="$x$", ylabel="$y$", xlim=xb, ylim=yb)
        panel.set_title(f"{letter}   {label}", loc="left", weight="bold", fontsize=8)
    save(figure, "trajectories")
