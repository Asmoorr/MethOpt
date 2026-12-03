"""Редактируемый листинг. Для повторного экспорта запустите этот файл."""

from html import escape
from pathlib import Path


TITLE = "Псевдокод метода Беллмана"
PROCEDURE = "solve(problem)"
LINES = (
    "R ← problem.resource            # общий запас",
    "n ← число направлений",
    "V ← пустая таблица              # отсутствующая запись означает None",
    "",
    "# s — остаток, a — сколько направлений уже получили ресурс.",
    "# a ∈ 0…H, где H — верхняя граница. Без ограничений a = 0.",
    "V[n + 1, 0, a] ← 0 для каждого допустимого итогового a",
    "",
    "# Обратный проход",
    "для k от n до 1:",
    "    для каждого состояния (s, a):   # на шаге 1 только (R, 0)",
    "        для каждого допустимого u ≤ s:   # на шаге n только u = s",
    "            a′ ← a + 1, если u > 0 и ведём счёт, иначе a",
    "            продолжение ← V[k + 1, s − u, a′]",
    "            если продолжение существует:",
    "                оценка ← rₖ(u) + продолжение   # вклад + остаток цели",
    "                обновить V[k, s, a] и выбор u по цели min или max",
    "                # При равенстве оценок сохраняем все лучшие u.",
    "",
    "# Прямой проход",
    "если V[1, R, 0] отсутствует: вернуть «Нет решения»",
    "(s, a) ← (R, 0)",
    "для k от 1 до n:",
    "    u ← наименьшее из лучших выделений для (k, s, a)",
    "    записать u в план и обновить s и a по тому же правилу",
    "вернуть V[1, R, 0] и план",
)


def export() -> None:
    """Сохраняет векторный листинг рядом с исходником."""
    width = 686
    panel_top = 53
    leading = 18
    panel_height = 54 + leading * len(LINES)
    height = panel_top + panel_height + 12
    svg = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title">',
        f'<title id="title">{escape(TITLE)}</title>',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="16" y="33" fill="#221d1a" font-family="Arial" font-size="24" '
        f'font-weight="700">{escape(TITLE)}</text>',
        f'<rect x="16" y="{panel_top}" width="{width - 32}" height="{panel_height}" rx="7"'
        ' fill="#f7efe0" stroke="#ded0ba"/>',
        f'<path d="M56 {panel_top + 38} V{panel_top + panel_height - 13}" stroke="#ded0ba"/>',
        '<g fill="#221d1a" font-family="JetBrains Mono, Consolas, monospace" font-size="14">',
        f'<text x="69" y="{panel_top + 27}" font-size="16" font-weight="700">{PROCEDURE}</text>',
    ]
    number = 0
    for index, line in enumerate(LINES, 1):
        if not line:
            continue
        number += 1
        y = panel_top + 33 + index * leading
        svg.append(f'<text x="46" y="{y}" text-anchor="end" fill="#685e51">{number}</text>')
        content = line.lstrip()
        indent = (len(line) - len(content)) // 4
        statement, marker, comment = content.partition("#")
        label = escape(statement.rstrip())
        if marker:
            gap = "&#160;&#160;" if statement else ""
            label += f'{gap}<tspan fill="#63564a">{escape(marker + comment)}</tspan>'
        svg.append(f'<text x="{69 + 22 * indent}" y="{y}">{label}</text>')

    svg.append("</g></svg>")
    Path(__file__).with_suffix(".svg").write_text("\n".join(svg) + "\n", encoding="utf-8")


if __name__ == "__main__":
    export()

