"""Единый набор постановок для вычислительных экспериментов."""

from math import cos, pi, sin, sqrt

from .models import Objective, PointArray

type BenchmarkCase = tuple[str, Objective, list[tuple[float, float]], float]


def bukin(point: PointArray) -> float:
    """Вычисляет функцию Букина в исходных координатах."""
    x, y = map(float, point)
    return 100 * sqrt(abs(y - 0.01 * x * x)) + 0.01 * abs(x + 10)


def rastrigin(point: PointArray) -> float:
    """Вычисляет функцию Растригина в исходных координатах."""
    x, y = map(float, point)
    return x * x + y * y + 10 * (2 - cos(2 * pi * x) - cos(2 * pi * y))


def eggholder(point: PointArray) -> float:
    """Вычисляет функцию Eggholder в исходных координатах."""
    x, y = map(float, point)
    return -(y + 47) * sin(sqrt(abs(y + x / 2 + 47))) - x * sin(
        sqrt(abs(x - y - 47))
    )


CASES: list[BenchmarkCase] = [
    ("Bukin", bukin, [(-15, -5), (-3, 3)], 0.0),
    ("Rastrigin", rastrigin, [(-5.12, 5.12)] * 2, 0.0),
    ("Eggholder", eggholder, [(-512, 512)] * 2, -959.6406627208507),
]
BUKIN_MINIMUM = (-10, 1)
