from dataclasses import dataclass
from typing import Literal

import sympy as sp


@dataclass(frozen=True)
class OptimizationProblem:
    """Целевая функция и ограничения-равенства

    :param variables: Вещественные переменные в порядке координат
    :param function: Целевая функция
    :param constraints: Левые части равенств g_i = 0
    """

    variables: tuple[sp.Symbol, ...]
    function: sp.Expr
    constraints: tuple[sp.Expr, ...]

    def __post_init__(self):
        """Проверяет размерность и свободные символы

        :return: None
        """
        if not self.variables or len(set(self.variables)) != len(self.variables):
            raise ValueError("Переменные должны быть различными.")

        if any(not isinstance(v, sp.Symbol) or v.is_real is not True for v in self.variables):
            raise ValueError("Переменные должны быть вещественными символами.")

        if not 1 <= len(self.constraints) <= len(self.variables):
            raise ValueError("Требуется от 1 до n ограничений-равенств.")

        for expression in (self.function, *self.constraints):
            if expression.free_symbols - set(self.variables):
                raise ValueError("В выражении есть неизвестные переменные.")

            if expression.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
                raise ValueError("Выражения не должны содержать бесконечность или nan.")


@dataclass(frozen=True)
class Step:
    """Этап аналитического исследования

    :param title: Название этапа
    :param lines: Символьные формулы и текстовые пояснения
    """

    title: str
    lines: tuple[str | sp.Basic | sp.MatrixBase, ...]


@dataclass(frozen=True)
class Candidate:
    """Проверенная вещественная точка

    :param point: Координаты
    :param value: Значение цели
    :param multipliers: Множители регулярной точки; None для нерегулярной
    :param kind: Тип по достаточным условиям второго порядка
    :param explanation: Основание классификации
    :param reduced_hessian: Матрица второй вариации на касательном пространстве
    """

    point: tuple[sp.Expr, ...]
    value: sp.Expr
    multipliers: tuple[sp.Expr, ...] | None
    kind: Literal["minimum", "maximum", "saddle", "isolated", "undetermined", "singular"]
    explanation: str
    reduced_hessian: sp.MatrixBase | None = None


@dataclass
class Solution:
    """Результат символьного поиска без предположения о глобальности

    :param status: analyzed при разобранных и классифицированных кандидатах, иначе partial
    :param candidates: Допустимые стационарные и нерегулярные точки
    :param history: Этапы решения
    :param unresolved: Неразобранные множества и семейства
    :param elapsed: Время вычисления без вывода
    """

    status: Literal["analyzed", "partial"]
    candidates: list[Candidate]
    history: list[Step]
    unresolved: list[str]
    elapsed: float
