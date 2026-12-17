"""Парный бенчмарк собственных методов ЛР5."""

from time import perf_counter

from lab05.optimizer import optimize, optimize_de, optimize_nm

from .console_tables import GroupSummary, print_summary, summarize
from .experiments import SEEDS, BenchmarkRow, write_results
from .models import LegacyResult
from .plotting import plot_bukin
from .problems import CASES


def main() -> None:
    """Запускает бенчмарк, обновляет книгу Excel и строит графики Букина."""
    rows: list[BenchmarkRow] = []
    traces: dict[str, LegacyResult] = {}
    summaries: list[tuple[str, str, GroupSummary]] = []
    for name, objective, bounds, optimum in CASES:
        methods = [("hybrid", optimize)]
        if name == "Bukin":
            methods += [("DE", optimize_de), ("NM", optimize_nm)]
        for method, solve in methods:
            group: list[BenchmarkRow] = []
            for seed in SEEDS:
                start = perf_counter()
                result = solve(objective, bounds, seed=seed)
                seconds = perf_counter() - start
                if name == "Bukin" and seed == 0:
                    traces[method] = result
                x, y = result["x"]
                group.append({
                    "function": name, "method": method, "seed": seed,
                    "x": x, "y": y, "f": result["f"],
                    "error": abs(result["f"] - optimum), "seconds": seconds,
                    "nfe": result["nfe"],
                })
            rows.extend(group)
            summaries.append((name, method, summarize(
                [row["error"] for row in group], [row["nfe"] for row in group],
                [1000 * row["seconds"] for row in group],
            )))
    print_summary("Бенчмарк собственных методов", summaries)
    write_results({"Бенчмарк": rows})
    plot_bukin(rows, traces)


if __name__ == "__main__":
    main()
