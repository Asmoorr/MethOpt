"""Компактная сводка парных экспериментов в консоли."""

from dataclasses import dataclass
from statistics import mean, median

from rich.console import Console
from rich.table import Table

from .experiments import SUCCESS_THRESHOLD


@dataclass(frozen=True)
class GroupSummary:
    """Статистика запусков одного метода на одной функции."""

    hits: int
    count: int
    min_error: float
    max_error: float
    mean_error: float
    median_error: float
    mean_nfe: float
    mean_ms: float
    median_ms: float


def summarize(
    errors: list[float], evaluations: list[int], milliseconds: list[float],
) -> GroupSummary:
    """Сводит ошибки, число вызовов и время для группы запусков."""
    return GroupSummary(
        sum(error <= SUCCESS_THRESHOLD for error in errors), len(errors),
        min(errors), max(errors), mean(errors), median(errors),
        mean(evaluations), mean(milliseconds), median(milliseconds),
    )


def print_summary(
    title: str, groups: list[tuple[str, str, GroupSummary]],
) -> None:
    """Печатает результаты групп в порядке проведения эксперимента."""
    table = Table(title=title, header_style="bold cyan", padding=(0, 0))
    table.add_column("Функция", no_wrap=True)
    table.add_column("Метод", no_wrap=True)
    for heading in ("Успех", "Мин.", "Макс.", "Средн.", "Мед.", "NFE", "мс"):
        table.add_column(heading, justify="right", no_wrap=True)
    for name, method, group in groups:
        table.add_row(
            name, method, f"{group.hits}/{group.count}",
            f"{group.min_error:.3g}", f"{group.max_error:.3g}",
            f"{group.mean_error:.3g}", f"{group.median_error:.3g}",
            f"{group.mean_nfe:.1f}", f"{group.mean_ms:.2f}",
        )
    Console().print(table)
