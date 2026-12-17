"""Общие настройки, измерения и запись результатов экспериментов."""

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, TypedDict

from .models import Bounds, LegacyResult, Objective, PointArray

OUTPUT_DIR = Path(__file__).resolve().parent / "results"
BUDGET = 10000
SEEDS = range(30)
SUCCESS_THRESHOLD = 1e-4


class SolverCall(Protocol):
    """Вызов собственного или эталонного метода в эксперименте."""

    def __call__(
        self, f: Objective, bounds: Bounds, max_nfe: int = BUDGET,
        seed: int | None = None,
    ) -> LegacyResult | None:
        """Запускает метод с указанными бюджетом и seed."""
        ...


class BenchmarkRow(TypedDict):
    """Строка сравнения методов по одному запуску."""

    function: str
    method: str
    seed: int
    x: float
    y: float
    f: float
    error: float
    seconds: float
    nfe: int


@dataclass
class CountedObjective:
    """Считает фактические вызовы и запоминает первую лучшую точку."""

    objective: Objective
    budget: int | None = None
    calls: int = field(init=False, default=0)
    value: float = field(init=False, default=float("inf"))
    point: tuple[float, float] | None = field(init=False, default=None)

    def __call__(self, point: PointArray) -> float:
        """Вычисляет цель и при сверке со SciPy обновляет минимум."""
        self.calls += 1
        if self.budget is not None:
            assert self.calls <= self.budget
        value = self.objective(point)
        if self.budget is not None and value < self.value:
            x, y = point
            self.value, self.point = value, (x, y)
        return value


def write_csv(name: str, rows: Sequence[Mapping[str, object]]) -> None:
    """Записывает строки с исходным порядком столбцов в каталог ЛР5."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / name).open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
