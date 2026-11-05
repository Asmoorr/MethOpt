from pathlib import Path
import sys

from config import Settings
from console_tables import print_solution
from lagrange import LagrangeSolver


def main() -> int:
    """Читает постановку, запускает метод и выводит исследование

    :return: 0 при разобранных конечных множествах, 1 при частичном ответе или ошибке
    """
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    try:
        directory = Path(__file__).resolve().parents[1]
        problem = Settings.read(directory / ".env").make_problem()

        result = LagrangeSolver().solve(problem)
        print_solution(result)

        return 0 if result.status == "analyzed" else 1
    except (ValueError, OSError, NotImplementedError) as error:
        print(f"Ошибка: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
