"""Compare standalone implementations and the hybrid with SciPy."""

import csv
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
from scipy.optimize import differential_evolution, minimize

from lab05.benchmark import CASES
from lab05.optimizer import optimize, optimize_de, optimize_nm


def scipy_de(f, bounds, budget, seed):
    differential_evolution(f, bounds, rng=np.random.default_rng(seed),
                           popsize=24, maxiter=budget // 48 - 1, polish=False,
                           tol=0, atol=0, mutation=(0.5, 1), recombination=0.9,
                           strategy="rand1bin")


def scipy_nm(f, bounds, budget, seed):
    x, y = np.random.default_rng(seed).random(2)
    simplex = np.array([[x, y], [x + (0.08 if x <= 0.92 else -0.08), y],
                        [x, y + (0.08 if y <= 0.92 else -0.08)]])
    low, high = np.asarray(bounds).T
    simplex = low + (high - low) * simplex
    minimize(f, simplex[0], bounds=bounds, method="Nelder-Mead",
             options=dict(initial_simplex=simplex, maxfev=budget,
                          xatol=1e-12, fatol=1e-12))


def main():
    methods = [("Our DE", optimize_de), ("SciPy DE", scipy_de),
               ("Our NM", optimize_nm), ("SciPy NM", scipy_nm),
               ("Our hybrid", optimize)]
    rows = []
    budget = 10000
    for name, objective, bounds, optimum in CASES:
        for method, solve in methods:
            group = []
            for seed in range(30):
                nfe = 0
                best = float("inf")
                point = None

                def counted(x):
                    nonlocal nfe, best, point
                    nfe += 1
                    assert nfe <= budget
                    value = objective(x)
                    if value < best:
                        best, point = value, tuple(x)
                    return value

                start = perf_counter()
                solve(counted, bounds, budget, seed)
                seconds = perf_counter() - start
                group.append(dict(function=name, method=method, seed=seed,
                                  x=point[0], y=point[1], f=best,
                                  error=abs(best - optimum), nfe=nfe, seconds=seconds))
            rows.extend(group)
            errors = [r["error"] for r in group]
            print(f"{name:10} {method:10} {sum(e <= 1e-4 for e in errors):2}/30 "
                  f"median={median(errors):.6g} mean={mean(errors):.6g} "
                  f"NFE={mean(r['nfe'] for r in group):.1f} "
                  f"ms={1000 * mean(r['seconds'] for r in group):.1f}", flush=True)
    with Path(__file__).with_name("scipy_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
