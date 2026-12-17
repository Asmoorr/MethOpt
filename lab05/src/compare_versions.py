"""Парное сравнение пяти версий гибрида."""

from functools import partial
from time import perf_counter
from typing import TypedDict

from lab05.optimizer import optimize

from . import variants
from .console_tables import GroupSummary, print_summary, summarize
from .experiments import (
    BUDGET, SEEDS, CountedObjective, SolverCall, write_results,
)
from .models import Bounds, Objective
from .optimizer import V4_DE_PERCENT
from .problems import CASES

DE_PREFIX_NFE = BUDGET * V4_DE_PERCENT // 100


class VersionRun(TypedDict):
    """Измерения одного запуска версии гибрида."""

    seed: int
    x: float
    y: float
    f: float
    error: float
    ms: float
    nfe: int
    switches: int


def measure(
    solve: SolverCall, f: Objective, bounds: Bounds, optimum: float, seed: int,
) -> tuple[list[float], VersionRun]:
    """Измеряет запуск и проверяет результат после остановки таймера."""
    counted = CountedObjective(f)
    start = perf_counter()
    result = solve(counted, bounds, seed=seed)
    milliseconds = (perf_counter() - start) * 1000
    assert result is not None
    history = result["history"]
    assert counted.calls == result["nfe"] == len(history) <= BUDGET
    assert result["f"] == f(result["x"]) == min(history)
    x, y = result["x"]
    return history, {
        "seed": seed, "x": x, "y": y, "f": result["f"],
        "error": abs(result["f"] - optimum), "ms": milliseconds,
        "nfe": counted.calls, "switches": len(result["switches"]),
    }


def main() -> None:
    """Сравнивает v0–v4 и подтверждает совпадение фазы DE у v0 и v4."""
    solvers: tuple[SolverCall, ...] = (
        partial(variants.optimize, version=0), partial(variants.optimize, version=1),
        partial(variants.optimize, version=2), partial(variants.optimize, version=3),
        optimize,
    )
    rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    summaries: list[tuple[str, str, GroupSummary]] = []
    for name, objective, bounds, optimum in CASES:
        for solve in solvers:
            measure(solve, objective, bounds, optimum, 100)
        groups: list[list[VersionRun]] = [[] for _ in solvers]
        for seed in SEEDS:
            histories: dict[int, list[float]] = {}
            for offset in range(len(solvers)):
                version = (seed + offset) % len(solvers)
                histories[version], run = measure(
                    solvers[version], objective, bounds, optimum, seed,
                )
                groups[version].append(run)
                rows.append({"function": name, "version": version, **run})
            prefix = histories[0][:DE_PREFIX_NFE]
            assert (
                len(prefix) == DE_PREFIX_NFE
                and prefix == histories[4][:DE_PREFIX_NFE]
            ), (name, seed)
        for version, group in enumerate(groups):
            statistics = summarize(
                [run["error"] for run in group], [run["nfe"] for run in group],
                [run["ms"] for run in group],
            )
            summaries.append((name, f"v{version}", statistics))
            summary_rows.append({
                "function": name, "version": version,
                "median_error": statistics.median_error,
                "mean_error": statistics.mean_error, "hits": statistics.hits,
                "median_ms": statistics.median_ms, "mean_ms": statistics.mean_ms,
                "mean_nfe": statistics.mean_nfe,
            })
    print_summary("Сравнение версий гибрида", summaries)
    write_results({"Версии": rows, "Сводка версий": summary_rows})


if __name__ == "__main__":
    main()
