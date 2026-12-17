"""Сравнение моментов перехода от DE к локальному поиску в гибриде v4."""

from functools import partial
from statistics import median

from .compare_versions import measure
from .console_tables import summarize
from .experiments import BUDGET, SEEDS, SUCCESS_THRESHOLD, write_results
from .models import Bounds, LegacyResult, Objective, OptimizationProblem
from .optimizer import OptimizationSolver
from .problems import CASES

SHARES = (5, 10, 12, 15, 20, 30, 40, 50, 60, 70, 80, 90)
BUKIN_SHARES = tuple(range(1, 16)) + SHARES[4:]


def solve_at(
    share: int, f: Objective, bounds: Bounds, max_nfe: int = BUDGET,
    seed: int | None = None,
) -> LegacyResult:
    limit = max_nfe * share // 100
    problem = OptimizationProblem(f, bounds)
    result = OptimizationSolver(max_nfe, seed, version=4, de_budget=limit).solve(problem)
    assert result.switches == (limit,)
    return result.as_dict()


def main() -> None:
    rows = []
    summary = []
    for name, objective, bounds, optimum in CASES:
        shares = BUKIN_SHARES if name == "Bukin" else SHARES
        groups = {share: [] for share in shares}
        solvers = {share: partial(solve_at, share) for share in shares}
        for solve in solvers.values():
            measure(solve, objective, bounds, optimum, seed=100)
        for seed in SEEDS:
            for offset in range(len(shares)):
                share = shares[(seed + offset) % len(shares)]
                history, run = measure(solvers[share], objective, bounds, optimum, seed)
                first_hit = next((
                    nfe for nfe, value in enumerate(history, 1)
                    if abs(value - optimum) <= SUCCESS_THRESHOLD
                ), None)
                row = {"function": name, "de_percent": share, **run, "first_hit_nfe": first_hit}
                groups[share].append(row)
                rows.append(row)
        for share, group in groups.items():
            errors = [run["error"] for run in group]
            statistics = summarize(errors, [run["nfe"] for run in group], [run["ms"] for run in group])
            hit_nfes = [run["first_hit_nfe"] for run in group if run["first_hit_nfe"] is not None]
            assert statistics.hits == len(hit_nfes)
            summary.append({
                "function": name, "de_percent": share, "hits": statistics.hits,
                "median_error": statistics.median_error, "max_error": max(errors),
                "min_error": min(errors),
                "mean_error": statistics.mean_error,
                "median_first_hit_nfe": median(hit_nfes) if hit_nfes else None,
                "mean_nfe": statistics.mean_nfe, "mean_ms": statistics.mean_ms,
                "median_ms": statistics.median_ms,
            })
        print(f"{name}: {len(shares) * len(SEEDS)} runs complete", flush=True)
    write_results({"Переключения": rows, "Сводка переключений": summary})


if __name__ == "__main__":
    main()
