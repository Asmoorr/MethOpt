"""Модели двумерной минимизации и снимок результата."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

type PointArray = NDArray[np.float64]
type Objective = Callable[[PointArray], float]
type Bounds = Sequence[Sequence[float]] | PointArray
type Score = tuple[float, float]
type Improvement = tuple[int, np.float64, np.float64]
type Vertex = tuple[Score, float, float]
type ArchiveEntry = tuple[Score, PointArray]


@dataclass(frozen=True)
class OptimizationProblem:
    """Минимизация функции двух переменных в исходных координатах.

    :param objective: Целевая функция, принимающая массив формы (2,).
    :param bounds: Пары нижней и верхней границ для каждой координаты.
    :param constraints: Функции неравенств в виде g(x) <= 0.
    """

    objective: Objective
    bounds: Bounds
    constraints: Iterable[Objective] | None = None

    def __post_init__(self) -> None:
        """Проверяет форму и границы и сохраняет входные данные задачи."""
        limits = np.asarray(self.bounds, dtype=float)
        if limits.shape != (2, 2) or not np.isfinite(limits).all():
            raise ValueError("Expected two finite bounds")
        if ((limits[:, 1] - limits[:, 0]) <= 0).any():
            raise ValueError("Expected increasing bounds and a positive budget")
        object.__setattr__(self, "bounds", tuple(map(tuple, limits)))
        constraints = () if self.constraints is None else tuple(self.constraints)
        object.__setattr__(self, "constraints", constraints)


class LegacyResult(TypedDict):
    """Словарь, возвращаемый публичными функциями оптимизации."""

    x: PointArray
    f: float
    nfe: int
    history: list[float]
    switches: list[int]
    trajectory: list[Improvement]
    feasible: bool


@dataclass(frozen=True)
class Solution:
    """Лучший результат и неизменяемый снимок одного запуска.

    :param point: Лучшая точка в исходных координатах.
    :param value: Значение цели в этой точке.
    :param history: Лучшая допустимая цель после каждого вызова, +∞ до первой
        допустимой точки.
    :param switches: Число выполненных вызовов на границах фаз DE и NM.
    :param trajectory: Номер вызова и координаты каждого улучшения оценки.
    :param feasible: Признак нулевого суммарного нарушения ограничений.
    """

    point: tuple[np.float64, np.float64]
    value: float
    history: tuple[float, ...]
    switches: tuple[int, ...]
    trajectory: tuple[Improvement, ...]
    feasible: bool

    @property
    def nfe(self) -> int:
        """Возвращает число фактических вызовов цели."""
        return len(self.history)

    def as_dict(self) -> LegacyResult:
        """Возвращает независимые массив и списки в прежнем формате."""
        return {
            "x": np.asarray(self.point),
            "f": self.value,
            "nfe": self.nfe,
            "history": list(self.history),
            "switches": list(self.switches),
            "trajectory": list(self.trajectory),
            "feasible": self.feasible,
        }


@dataclass
class RunState:
    """Координаты, генератор и изменяемые данные одного запуска."""

    objective: Objective
    constraints: Iterable[Objective]
    lower: PointArray
    width: PointArray
    rng: np.random.Generator
    best: Score = (float("inf"), float("inf"))
    best_point: PointArray | None = None
    history: list[float] = field(default_factory=list)
    switches: list[int] = field(default_factory=list)
    trajectory: list[Improvement] = field(default_factory=list)

    @property
    def nfe(self) -> int:
        """Возвращает число уже выполненных вызовов цели."""
        return len(self.history)

    def evaluate(
        self, point: PointArray, physical_point: PointArray | None = None,
    ) -> Score:
        """Оценивает точку из [0, 1]², при наличии использует готовые координаты."""
        if physical_point is None:
            physical_point = self.lower + self.width * point
        value = float(self.objective(physical_point))
        violation = sum(max(0.0, float(g(physical_point))) for g in self.constraints)
        score = (violation, value)
        if self.best_point is None or score < self.best:
            self.best = score
            self.best_point = physical_point.copy()
            x, y = self.best_point
            self.trajectory.append((self.nfe + 1, x, y))
        self.history.append(self.best[1] if self.best[0] == 0 else float("inf"))
        return score

    def solution(self) -> Solution:
        """Сохраняет результат и историю в неизменяемом виде."""
        assert self.best_point is not None
        x, y = self.best_point
        return Solution(
            (x, y), self.best[1], tuple(self.history), tuple(self.switches),
            tuple(self.trajectory), self.best[0] == 0,
        )
