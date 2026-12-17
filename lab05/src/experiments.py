"""Общие настройки, измерения и запись результатов экспериментов."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Protocol, TypedDict

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .models import Bounds, LegacyResult, Objective, PointArray

OUTPUT_DIR = Path(__file__).resolve().parent / "results"
RESULTS_BOOK = OUTPUT_DIR / "experiments.xlsx"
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


def write_results(tables: Mapping[str, Sequence[Mapping[str, object]]]) -> None:
    """Обновляет листы эксперимента в общей книге, сохраняя остальные листы."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if RESULTS_BOOK.exists():
        book = load_workbook(RESULTS_BOOK)
    else:
        book = Workbook()
        book.remove(book.active)
    for name, rows in tables.items():
        index = book.sheetnames.index(name) if name in book.sheetnames else len(book.sheetnames)
        if name in book:
            del book[name]
        sheet = book.create_sheet(name, index)
        columns = list(rows[0])
        sheet.append(columns)
        for row in rows:
            sheet.append([row[column] for column in columns])
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.sheet_view.showGridLines = False
        for cell, column in zip(sheet[1], columns):
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="19394D")
            cell.alignment = Alignment(vertical="center")
            sheet.column_dimensions[get_column_letter(cell.column)].width = max(16, len(column) + 3)
            for entry in sheet.iter_cols(min_col=cell.column, max_col=cell.column, min_row=2):
                for value in entry:
                    if "error" in column or column in {"f", "x", "y"}:
                        value.number_format = "0.000000E+00"
                    elif column.endswith("_ms") or column in {"ms", "mean_nfe", "median_first_hit_nfe"}:
                        value.number_format = "0.00"
        sheet.row_dimensions[1].height = 23
    with NamedTemporaryFile(dir=OUTPUT_DIR, suffix=".xlsx", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        book.save(temporary_path)
        temporary_path.replace(RESULTS_BOOK)
    finally:
        temporary_path.unlink(missing_ok=True)
        book.close()
