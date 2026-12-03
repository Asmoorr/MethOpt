from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from typing import Literal


type Reward = int | float | Fraction


@dataclass(frozen=True)
class AllocationStage:
    """Направление, которому можно выделить часть ресурса

    :param name: Название направления
    :param rewards: Вклад rₖ(u), индексированный по количеству ресурса u
    :param allowed: Допустимые u, по умолчанию все индексы таблицы
    """

    name: str
    rewards: tuple[Reward, ...]
    allowed: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        """Проверяет таблицу и сохраняет допустимые выделения по возрастанию."""
        rewards = tuple(self.rewards)
        if not self.name.strip() or not rewards:
            raise ValueError("Для каждого направления нужны название и таблица вкладов.")
        if any(type(value) not in (int, float, Fraction)
               or (isinstance(value, float) and not isfinite(value)) for value in rewards):
            raise ValueError("Вклады должны быть конечными числами.")

        allowed = tuple(range(len(rewards))) if self.allowed is None else tuple(self.allowed)
        if not allowed or any(type(u) is not int or not 0 <= u < len(rewards) for u in allowed):
            raise ValueError("Допустимые выделения должны быть целыми индексами таблицы вкладов.")
        if len(set(allowed)) != len(allowed):
            raise ValueError("Допустимые выделения не должны повторяться.")

        object.__setattr__(self, "rewards", rewards)
        object.__setattr__(self, "allowed", tuple(sorted(allowed)))


@dataclass(frozen=True)
class AllocationProblem:
    """Задача полного распределения целочисленного ресурса

    :param resource: Общий объём ресурса
    :param stages: Направления в порядке восстановления плана
    :param sense: Максимизация или минимизация суммы вкладов
    :param active_bounds: Границы числа направлений с положительным выделением
    """

    resource: int
    stages: tuple[AllocationStage, ...]
    sense: Literal["max", "min"] = "max"
    active_bounds: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        """Проверяет объём ресурса, направления и границы."""
        if type(self.resource) is not int or self.resource < 0:
            raise ValueError("Общий объём ресурса должен быть целым неотрицательным числом.")

        stages = tuple(self.stages)
        if not stages or any(not isinstance(stage, AllocationStage) for stage in stages):
            raise ValueError("Укажите хотя бы одно направление распределения.")
        if self.sense not in ("min", "max"):
            raise ValueError("Направление оптимизации: min или max.")

        if self.active_bounds is not None:
            bounds = tuple(self.active_bounds)
            if (len(bounds) != 2 or any(type(value) is not int for value in bounds)
                    or not 0 <= bounds[0] <= bounds[1] <= len(stages)):
                raise ValueError("Границы числа получателей должны лежать между 0 и числом направлений.")
            object.__setattr__(self, "active_bounds", bounds)

        object.__setattr__(self, "stages", stages)


@dataclass(frozen=True)
class State:
    """Остаток ресурса и число направлений, уже получивших ресурс."""

    remaining: int
    active: int = 0


@dataclass(frozen=True)
class Transition:
    """Проверенное выделение, его вклад и значение продолжения."""

    allocation: int
    reward: Fraction
    next_state: State
    continuation: Fraction | None
    total: Fraction | None


@dataclass(frozen=True)
class Step:
    """Снимок расчёта Vₖ для одного состояния.

    None в value означает, что допустимого продолжения нет.
    """

    number: int
    state: State
    transitions: tuple[Transition, ...]
    value: Fraction | None
    optimal_allocations: tuple[int, ...]


@dataclass(frozen=True)
class PlanStep:
    """Выбранный переход прямого прохода."""

    number: int
    state: State
    transition: Transition


@dataclass(frozen=True)
class Solution:
    """Статус, значение цели, план и история обоих проходов."""

    status: Literal["optimal", "infeasible"]
    value: Fraction | None
    allocation: tuple[int, ...] | None
    history: tuple[Step, ...]
    plan: tuple[PlanStep, ...]
    elapsed: float
