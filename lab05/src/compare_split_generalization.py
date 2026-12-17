"""Парное сравнение двух распределений бюджета на девяти функциях."""

from functools import partial
from math import comb, cos, e, exp, pi, sqrt
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

from .compare_switches import solve_at
from .compare_versions import measure
from .experiments import BUDGET, OUTPUT_DIR, SUCCESS_THRESHOLD, write_results
from .models import PointArray
from .problems import CASES, BenchmarkCase

SHARES = (12, 60)
SEEDS = range(100, 160)


def sphere(point: PointArray) -> float:
    x, y = map(float, point)
    return x*x + y*y


def rosenbrock(point: PointArray) -> float:
    x, y = map(float, point)
    return 100*(y-x*x)**2 + (1-x)**2


def beale(point: PointArray) -> float:
    x, y = map(float, point)
    return (1.5-x+x*y)**2 + (2.25-x+x*y*y)**2 + (2.625-x+x*y**3)**2


def ackley(point: PointArray) -> float:
    x, y = map(float, point)
    return 20 + e - 20*exp(-.2*sqrt((x*x+y*y)/2)) - exp((cos(2*pi*x)+cos(2*pi*y))/2)


def griewank(point: PointArray) -> float:
    x, y = map(float, point)
    return 1 + (x*x+y*y)/4000 - cos(x)*cos(y/sqrt(2))


def easom(point: PointArray) -> float:
    x, y = map(float, point)
    return -cos(x)*cos(y)*exp(-((x-pi)**2+(y-pi)**2))


EXTRA_CASES: list[BenchmarkCase] = [
    ("Sphere", sphere, [(-5.12, 5.12)] * 2, 0.),
    ("Rosenbrock", rosenbrock, [(-5., 10.)] * 2, 0.),
    ("Beale", beale, [(-4.5, 4.5)] * 2, 0.),
    ("Ackley", ackley, [(-32.768, 32.768)] * 2, 0.),
    ("Griewank", griewank, [(-600., 600.)] * 2, 0.),
    ("Easom", easom, [(-100., 100.)] * 2, -1.),
]


def main() -> None:
    runs, summary, comparisons = [], [], []
    figure, panels = plt.subplots(3, 3, figsize=(10, 7.5), sharex=True, sharey=True,
                                 layout="constrained")
    for (name, objective, bounds, optimum), panel in zip(CASES + EXTRA_CASES, panels.flat):
        groups = {share: [] for share in SHARES}
        solvers = {share: partial(solve_at, share) for share in SHARES}
        for solve in solvers.values():
            measure(solve, objective, bounds, optimum, seed=99)
        for seed in SEEDS:
            histories = {}
            for share in SHARES[::1 if seed % 2 == 0 else -1]:
                history, run = measure(solvers[share], objective, bounds, optimum, seed)
                histories[share] = history
                first_hit = next((i for i, value in enumerate(history, 1)
                                  if abs(value - optimum) <= SUCCESS_THRESHOLD), None)
                row = {"function": name, "de_percent": share, **run, "first_hit_nfe": first_hit}
                groups[share].append(row)
                runs.append(row)
            prefix = BUDGET * SHARES[0] // 100
            assert histories[12][:prefix] == histories[60][:prefix], (name, seed)
        for share, color in zip(SHARES, ("#176682", "#9d481f")):
            group = groups[share]
            hits = sorted(row["first_hit_nfe"] for row in group if row["first_hit_nfe"] is not None)
            errors = [row["error"] for row in group]
            summary.append({
                "function": name, "de_percent": share,
                "domain": str(bounds), "optimum": optimum, "hits_1e-4": len(hits),
                "hits_1e-2": sum(error <= 1e-2 for error in errors),
                "hits_1e-6": sum(error <= 1e-6 for error in errors),
                "median_error": median(errors), "worst_error": max(errors),
                "median_first_hit_nfe": median(hits) if hits else None,
                "median_total_nfe": median(row["nfe"] for row in group),
                "median_ms": median(row["ms"] for row in group),
            })
            panel.step([0, *hits, BUDGET], np.r_[0, np.arange(1, len(hits)+1), len(hits)]/len(SEEDS),
                       where="post", label=f"{share}/{100-share}", color=color, linewidth=1.6)
        pairs = list(zip(groups[12], groups[60]))
        early_only = sum(a["first_hit_nfe"] is not None and b["first_hit_nfe"] is None for a,b in pairs)
        late_only = sum(a["first_hit_nfe"] is None and b["first_hit_nfe"] is not None for a,b in pairs)
        discordant = early_only + late_only
        p_value = min(1., 2*sum(comb(discordant,i) for i in range(min(early_only,late_only)+1))/2**discordant)
        comparisons.append({
            "function": name, "only_12_hit": early_only, "only_60_hit": late_only,
            "both_hit": sum(a["first_hit_nfe"] is not None and b["first_hit_nfe"] is not None for a,b in pairs),
            "mcnemar_exact_p": p_value,
        })
        panel.set(title=name, xlim=(0, BUDGET), ylim=(0, 1.04))
        panel.grid(alpha=.22)
        print(name, [(r["de_percent"], r["hits_1e-4"], r["median_first_hit_nfe"])
                     for r in summary[-2:]], flush=True)
    panels[0,0].legend(loc="lower right", frameon=False)
    figure.supxlabel("Число вычислений функции")
    figure.supylabel("Доля запусков, достигших ошибки ≤ 10⁻⁴")
    figure.savefig(OUTPUT_DIR / "split-generalization.svg")
    plt.close(figure)
    write_results({"Универсальность": summary, "Парные исходы": comparisons, "Расширенные запуски": runs})


if __name__ == "__main__":
    main()
