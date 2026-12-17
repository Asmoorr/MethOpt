"""Совместимая точка входа для экспериментальных гибридов ЛР5."""

from collections.abc import Iterable
from typing import Literal

from .models import Bounds, LegacyResult, Objective, OptimizationProblem
from .optimizer import OptimizationSolver


def optimize(
    f: Objective, bounds: Bounds, max_nfe: int = 10000, seed: int | None = None,
    constraints: Iterable[Objective] | None = None, *,
    version: Literal[0, 1, 2, 3, 4] = 1,
) -> LegacyResult:
    """Запускает гибрид v0–v4 с общим бюджетом вычислений цели."""
    if version not in (0, 1, 2, 3, 4):
        raise ValueError("Expected version 0, 1, 2, 3 or 4")
    problem = OptimizationProblem(f, bounds, constraints)
    return OptimizationSolver(max_nfe, seed, version=version).solve(problem).as_dict()
