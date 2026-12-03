from fractions import Fraction
from itertools import groupby

from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from models import AllocationProblem, Solution


SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def _format_value(value: Fraction | None, sense: str) -> str:
    """Готовит точное значение или обозначение недопустимого состояния."""
    if value is None:
        return "−∞" if sense == "max" else "+∞"
    return str(value)


def _make_table(*headings: str) -> Table:
    """Создаёт таблицу с числовыми столбцами."""
    table = Table(box=box.ROUNDED, header_style="bold cyan", border_style="dim", padding=(0, 1))
    for heading in headings:
        table.add_column(heading, justify="right")
    return table


def _print_calculation(console: Console, problem: AllocationProblem, result: Solution) -> None:
    """Печатает проверенные переходы и оптимумы из обратного прохода."""
    track_active = problem.active_bounds is not None
    for number, steps in groupby(result.history, key=lambda step: step.number):
        stage = problem.stages[number - 1]
        index = str(number).translate(SUBSCRIPTS)
        next_index = str(number + 1).translate(SUBSCRIPTS)
        current_state = ("s", "Получили") if track_active else ("s",)
        next_state = (f"s − u{index}", "После шага") if track_active else (f"s − u{index}",)
        table = _make_table(
            *current_state, f"u{index}", f"r{index}(u)", *next_state,
            f"V{next_index}", "Сумма", f"V{index}",
        )

        console.print(Text(f"Шаг {number}. {stage.name}", style="bold cyan"))
        for step in steps:
            state_cells = (str(step.state.remaining),)
            if track_active:
                state_cells += (str(step.state.active),)

            if not step.transitions:
                empty_cells = ("—",) * (4 + len(next_state))
                table.add_row(*state_cells, *empty_cells, _format_value(step.value, problem.sense),
                              end_section=True)

            for row, item in enumerate(step.transitions):
                next_cells = (str(item.next_state.remaining),)
                if track_active:
                    next_cells += (str(item.next_state.active),)
                optimal = item.allocation in step.optimal_allocations
                value = _format_value(step.value, problem.sense)
                table.add_row(
                    *state_cells, str(item.allocation), str(item.reward), *next_cells,
                    _format_value(item.continuation, problem.sense),
                    _format_value(item.total, problem.sense),
                    value if optimal or (step.value is None and row == 0) else "",
                    style="bold green" if optimal else None,
                    end_section=row == len(step.transitions) - 1,
                )

        console.print(table)
        console.print()


def print_solution(problem: AllocationProblem, result: Solution) -> None:
    """Выводит условия, ход метода Беллмана и результат.

    :param problem: Исходная задача распределения
    :param result: Результат с историей обоих проходов
    """
    console = Console()
    console.print(Text("Метод Беллмана", style="bold cyan"))
    console.print(Text(f"Ресурс: {problem.resource}. Цель: {'максимум' if problem.sense == 'max' else 'минимум'}."))
    for number, stage in enumerate(problem.stages, 1):
        console.print(Text(f"{number}. {stage.name}. Допустимые выделения: {stage.allowed}."))

    if problem.active_bounds is not None:
        lower, upper = problem.active_bounds
        console.print(Text(f"Число направлений с положительным выделением: от {lower} до {upper}."))

    console.print()
    console.print(Text("Обратный расчёт", style="bold cyan"))
    console.print(Text("После последнего шага допустим только нулевой остаток с выполненными ограничениями."))
    _print_calculation(console, problem, result)

    if result.allocation is None:
        console.print(Text("Статус: допустимого распределения нет.", style="bold yellow"))
        console.print(Text("Причина: из начального состояния нет допустимого продолжения."))
    else:
        console.print(Text("Восстановление стратегии", style="bold cyan"))
        table = _make_table("Шаг", "Остаток s", "Выделено u", "Новый остаток", "Вклад")
        for step in result.plan:
            item = step.transition
            table.add_row(
                str(step.number), str(step.state.remaining), str(item.allocation),
                str(item.next_state.remaining), str(item.reward),
            )
        console.print(table)
        console.print(Text("Статус: найден оптимум.", style="bold cyan"))
        console.print(Text(f"Распределение: {result.allocation}."))
        console.print(Text(f"Значение цели: {result.value}."))

    console.print(Text(f"Время расчёта: {result.elapsed:.6f} с"))
