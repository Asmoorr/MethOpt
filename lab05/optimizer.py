"""Совместимые точки входа для базовых методов ЛР5."""

from collections.abc import Iterable

if __package__:
    from .src.models import Bounds, LegacyResult, Objective, OptimizationProblem
    from .src.optimizer import OptimizationSolver
else:
    from src.models import Bounds, LegacyResult, Objective, OptimizationProblem
    from src.optimizer import OptimizationSolver


def optimize(
    f: Objective, bounds: Bounds, max_nfe: int = 10000, seed: int | None = None,
    constraints: Iterable[Objective] | None = None, **params: object,
) -> LegacyResult:
    """Запускает гибрид v4 с общим бюджетом вычислений цели.

    Дополнительные именованные аргументы принимаются для совместимости.
    """
    problem = OptimizationProblem(f, bounds, constraints)
    return OptimizationSolver(max_nfe, seed, version=4).solve(problem).as_dict()


def optimize_de(
    f: Objective, bounds: Bounds, max_nfe: int = 10000, seed: int | None = None,
    constraints: Iterable[Objective] | None = None,
) -> LegacyResult:
    """Запускает отдельную дифференциальную эволюцию."""
    problem = OptimizationProblem(f, bounds, constraints)
    return OptimizationSolver(max_nfe, seed, mode="de").solve(problem).as_dict()


def optimize_nm(
    f: Objective, bounds: Bounds, max_nfe: int = 10000, seed: int | None = None,
    constraints: Iterable[Objective] | None = None,
) -> LegacyResult:
    """Запускает отдельный метод Нелдера — Мида."""
    problem = OptimizationProblem(f, bounds, constraints)
    return OptimizationSolver(max_nfe, seed, mode="nm").solve(problem).as_dict()
