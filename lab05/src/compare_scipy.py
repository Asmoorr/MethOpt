"""Сверка собственных методов с реализациями SciPy."""

from collections.abc import Callable
from time import perf_counter

import numpy as np
from scipy.optimize import differential_evolution, minimize

from lab05.optimizer import optimize, optimize_de, optimize_nm

from .console_tables import GroupSummary, print_summary, summarize
from .experiments import (
    BUDGET, SEEDS, BenchmarkRow, CountedObjective, write_results,
)
from .models import Bounds, LegacyResult, Objective
from .problems import CASES

type ReferenceCall = Callable[[Objective, Bounds, int, int], LegacyResult | None]


def scipy_de(f: Objective, bounds: Bounds, budget: int, seed: int) -> None:
    """Запускает SciPy DE с популяцией из 48 точек без полировки."""
    differential_evolution(
        f, bounds, rng=np.random.default_rng(seed), popsize=24,
        maxiter=budget // 48 - 1, polish=False, tol=0, atol=0, mutation=(0.5, 1),
        recombination=0.9, strategy="rand1bin",
    )


def scipy_nm(f: Objective, bounds: Bounds, budget: int, seed: int) -> None:
    """Запускает SciPy NM со стартовым симплексом базового метода."""
    x, y = np.random.default_rng(seed).random(2)
    simplex = np.array([
        [x, y], [x + (0.08 if x <= 0.92 else -0.08), y],
        [x, y + (0.08 if y <= 0.92 else -0.08)],
    ])
    lower, upper = np.asarray(bounds).T
    simplex = lower + (upper - lower) * simplex
    minimize(
        f, simplex[0], bounds=bounds, method="Nelder-Mead",
        options={
            "initial_simplex": simplex, "maxfev": budget,
            "xatol": 1e-12, "fatol": 1e-12,
        },
    )


def main() -> None:
    """Сравнивает методы на одинаковых задачах, бюджетах и seed."""
    methods: list[tuple[str, ReferenceCall]] = [
        ("Our DE", optimize_de), ("SciPy DE", scipy_de),
        ("Our NM", optimize_nm), ("SciPy NM", scipy_nm), ("Our hybrid", optimize),
    ]
    rows: list[BenchmarkRow] = []
    summaries: list[tuple[str, str, GroupSummary]] = []
    for name, objective, bounds, optimum in CASES:
        for method, solve in methods:
            group: list[BenchmarkRow] = []
            for seed in SEEDS:
                counted = CountedObjective(objective, BUDGET)
                start = perf_counter()
                solve(counted, bounds, BUDGET, seed)
                seconds = perf_counter() - start
                assert counted.point is not None
                x, y = counted.point
                group.append({
                    "function": name, "method": method, "seed": seed,
                    "x": x, "y": y, "f": counted.value,
                    "error": abs(counted.value - optimum), "nfe": counted.calls,
                    "seconds": seconds,
                })
            rows.extend(group)
            summaries.append((name, method, summarize(
                [row["error"] for row in group], [row["nfe"] for row in group],
                [1000 * row["seconds"] for row in group],
            )))
    print_summary("Сравнение со SciPy", summaries)
    write_results({"Сравнение со SciPy": rows})


if __name__ == "__main__":
    main()
