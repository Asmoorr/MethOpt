"""Run paired benchmarks from the repository root."""

import csv
from math import cos, pi, sin, sqrt
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from lab05.optimizer import optimize, optimize_de, optimize_nm


def bukin(point):
    x, y = map(float, point)
    return 100 * sqrt(abs(y - 0.01 * x * x)) + 0.01 * abs(x + 10)


def rastrigin(point):
    x, y = map(float, point)
    return x * x + y * y + 10 * (2 - cos(2 * pi * x) - cos(2 * pi * y))


def eggholder(point):
    x, y = map(float, point)
    return -(y + 47) * sin(sqrt(abs(y + x / 2 + 47))) - x * sin(sqrt(abs(x - y - 47)))


CASES = [
    ("Bukin", bukin, [(-15, -5), (-3, 3)], 0.0),
    ("Rastrigin", rastrigin, [(-5.12, 5.12)] * 2, 0.0),
    ("Eggholder", eggholder, [(-512, 512)] * 2, -959.6406627208507),
]


def main():
    rows = []
    traces = {}
    for name, objective, bounds, optimum in CASES:
        methods = [("hybrid", optimize)]
        if name == "Bukin":
            methods += [("DE", optimize_de), ("NM", optimize_nm)]
        for method, solve in methods:
            group = []
            for seed in range(30):
                start = perf_counter()
                result = solve(objective, bounds, seed=seed)
                seconds = perf_counter() - start
                if name == "Bukin" and seed == 0:
                    traces[method] = result
                x, y = result["x"]
                error = abs(result["f"] - optimum)
                group.append(dict(function=name, method=method, seed=seed, x=x, y=y,
                                  f=result["f"], error=error, seconds=seconds,
                                  nfe=result["nfe"]))
            rows.extend(group)
            errors = [r["error"] for r in group]
            print(f"{name:10} {method:6} hit={sum(e <= 1e-4 for e in errors):2}/30 "
                  f"min={min(errors):.6g} max={max(errors):.6g} "
                  f"mean={mean(errors):.6g} median={median(errors):.6g} "
                  f"NFE={mean(r['nfe'] for r in group):.1f} "
                  f"ms={1000 * mean(r['seconds'] for r in group):.2f}", flush=True)
    with Path(__file__).with_name("results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot_bukin(rows, traces)



def plot_bukin(rows, traces):
    import matplotlib.pyplot as plt
    import numpy as np

    methods = list(traces)
    figure, (errors, convergence) = plt.subplots(1, 2, figsize=(10, 4),
                                                 layout="constrained")
    errors.boxplot([[r["error"] for r in rows if r["function"] == "Bukin"
                     and r["method"] == method] for method in methods],
                   tick_labels=methods)
    errors.axhline(1e-4, color="black", linestyle=":", label="Success threshold")
    errors.set(yscale="log", ylabel="Absolute error")
    errors.legend()
    for method, result in traces.items():
        convergence.plot(range(1, result["nfe"] + 1), result["history"], label=method)
        for switch in result["switches"]:
            convergence.axvline(switch, color="black", linestyle=":")
    convergence.set(yscale="log", xlabel="NFE", ylabel="Best f", title="Bukin, seed 0")
    convergence.legend()
    figure.savefig(Path(__file__).with_name("convergence.png"), dpi=160)
    plt.close(figure)

    figure, panels = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    x, y = np.meshgrid(np.linspace(-15, -5, 350), np.linspace(-3, 3, 350))
    z = 100 * np.sqrt(np.abs(y - 0.01 * x * x)) + 0.01 * np.abs(x + 10)
    for panel, method in zip(panels, methods):
        panel.contour(x, y, z, levels=18, colors="0.75", linewidths=0.6)
        _, tx, ty = np.asarray(traces[method]["trajectory"]).T
        panel.plot(tx, ty, ".-", markersize=2, linewidth=0.8)
        panel.scatter([-10], [1], marker="*", color="black", label="Global minimum")
        panel.set(title=method, xlabel="x", ylabel="y", xlim=(-15, -5), ylim=(-3, 3))
    panels[0].legend()
    figure.savefig(Path(__file__).with_name("trajectories.png"), dpi=160)
    plt.close(figure)

if __name__ == "__main__":
    main()

