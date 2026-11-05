import re

from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text
import sympy as sp
from sympy.printing.pretty.pretty import PrettyPrinter
from sympy.printing.pretty.pretty_symbology import pretty_use_unicode
from sympy.printing.pretty.stringpict import prettyForm

from models import Candidate, Solution


KINDS = {
    "minimum": "Локальный минимум", "maximum": "Локальный максимум",
    "saddle": "Седловая", "isolated": "Изолированная",
    "undetermined": "Нужен дополнительный анализ", "singular": "Нерегулярная",
}
SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
SUPERSCRIPTS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


class ConsoleMathPrinter(PrettyPrinter):
    """Записывает целые степени символов в той же строке, что и основание"""

    def _print_Pow(self, power):
        if power.base.is_Symbol and power.exp.is_Integer and power.exp > 0:
            base = str(self._print(power.base))
            exponent = str(power.exp).translate(SUPERSCRIPTS)

            return prettyForm(base + exponent, binding=prettyForm.POW)

        return super()._print_Pow(power)


def format_math(expression, width: int | None = None) -> str:
    """Готовит математическую запись с корнями, степенями и матрицами

    :param expression: Символьное выражение или матрица
    :param width: Ширина блока; None запрещает перенос формулы
    :return: Многострочная запись для моноширинной консоли
    """
    aliases = {
        symbol: sp.Symbol(re.sub(r"lambda(\d+)",
                                 lambda match: "λ" + match[1].translate(SUBSCRIPTS), symbol.name))
        for symbol in expression.free_symbols
        if isinstance(symbol, sp.Dummy) or "lambda" in symbol.name
    }
    expression = expression.xreplace(aliases)

    printer = ConsoleMathPrinter({
        "use_unicode": True,
        "wrap_line": width is not None,
        "num_columns": width or 80,
    })

    previous_unicode = pretty_use_unicode(True)

    try:
        return printer.doprint(expression)
    finally:
        pretty_use_unicode(previous_unicode)


def _print_formula(console: Console, expression) -> None:
    """Выводит формулу с сохранением выравнивания строк

    :param console: Консоль Rich
    :param expression: Выражение или матрица
    :return: None
    """
    formula = format_math(expression, max(20, console.width - 4))
    indented = "\n".join("    " + line for line in formula.splitlines())
    console.print(Text(indented), soft_wrap=True)
    console.print()


def _print_candidate(console: Console, candidate: Candidate, number: int) -> None:
    """Показывает одну точку и матрицу второй вариации отдельным блоком

    :param console: Консоль Rich
    :param candidate: Проверенная точка
    :param number: Номер точки в итоговой таблице
    :return: None
    """
    name = "P" + str(number).translate(SUBSCRIPTS)
    console.print(Text(f"{name} · {KINDS[candidate.kind]}", style="bold"))

    point = sp.Eq(sp.Symbol(name), sp.Tuple(*candidate.point), evaluate=False)
    value = sp.Eq(sp.Symbol(f"f({name})"), candidate.value, evaluate=False)
    _print_formula(console, point)
    _print_formula(console, value)

    if candidate.reduced_hessian is not None:
        matrix = sp.Eq(sp.Symbol("Zᵀ Hₗ Z"), candidate.reduced_hessian, evaluate=False)
        _print_formula(console, matrix)

    console.print(Text(candidate.explanation))
    console.print()


def print_solution(result: Solution) -> None:
    """Показывает формулы, кандидатов и границы полученного ответа

    :param result: Результат символьного исследования
    :return: None
    """
    console = Console()

    for number, step in enumerate(result.history, 1):
        console.print(Text(f"\n{number:02d}. {step.title}", style="bold cyan"))
        console.print()

        for line in step.lines:
            if isinstance(line, str):
                console.print(Text(line.replace("g_i", "gᵢ")))
                console.print()
            else:
                _print_formula(console, line)

    number = len(result.history) + 1
    console.print(Text(f"\n{number:02d}. Проверка и классификация", style="bold cyan"))
    console.print(Text("Hₗ — Гессиан Лагранжа; столбцы Z — базис касательного пространства.", style="dim"))
    console.print()

    for index, candidate in enumerate(result.candidates, 1):
        _print_candidate(console, candidate, index)

    if not result.candidates:
        console.print("Изолированные допустимые кандидаты не найдены.")
        console.print()

    table = Table(title="Итоговые точки", box=box.ROUNDED,
                  header_style="bold cyan", border_style="dim", padding=(0, 1))
    table.add_column("№", no_wrap=True)
    table.add_column("Координаты", no_wrap=True)
    table.add_column("f", justify="right", no_wrap=True)
    table.add_column("λ", no_wrap=True)
    table.add_column("Характер")

    for index, candidate in enumerate(result.candidates, 1):
        point = format_math(sp.Tuple(*candidate.point))
        value = format_math(candidate.value)
        multipliers = "—" if candidate.multipliers is None else format_math(sp.Tuple(*candidate.multipliers))
        table.add_row(str(index), Text(point), Text(value), Text(multipliers), KINDS[candidate.kind])

    console.print(table)
    console.print()

    if result.candidates:
        low = min(result.candidates, key=lambda c: float(sp.N(c.value)))
        high = max(result.candidates, key=lambda c: float(sp.N(c.value)))

        console.print("Наименьшее значение среди найденных кандидатов:")
        _print_formula(console, low.value)

        console.print("Наибольшее значение среди найденных кандидатов:")
        _print_formula(console, high.value)

    console.print(Text("Глобальность требует отдельного обоснования существования и полноты поиска."))

    if result.unresolved:
        console.print()
        console.print(Text("Требуется дополнительное исследование", style="bold yellow"))

        for message in result.unresolved:
            message = re.sub(r"_?lambda(\d+)",
                             lambda match: "λ" + match[1].translate(SUBSCRIPTS), message)
            console.print(Text(message, style="yellow"))

    status = "Кандидаты исследованы" if result.status == "analyzed" else "Частичный результат"
    console.print()
    console.print(Text(f"Статус: {status}", style="bold cyan"))
    console.print(Text(f"Время расчёта: {result.elapsed:.6f} с"))
