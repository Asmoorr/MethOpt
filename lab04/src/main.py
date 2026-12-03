import sys

from bellman import BellmanSolver
from console_tables import print_solution
from models import AllocationProblem, AllocationStage


def main() -> int:
    """Решает вариант 11 и выводит таблицы Беллмана.

    :return: 0 при найденном оптимуме, 1 при ошибке или отсутствии плана
    """
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    try:
        problem = AllocationProblem(
            resource=4,
            stages=(
                AllocationStage("Метод А", (0, 2, 7, 12, 16), (0, 2, 3, 4)),
                AllocationStage("Метод Б", (0, 5, 9, 12, 14), (1, 2, 3, 4)),
                AllocationStage("Метод В", (0, 3, 8, 13, 17)),
            ),
        )

        result = BellmanSolver().solve(problem)
        print_solution(problem, result)

        return 0 if result.status == "optimal" else 1
    except ValueError as error:
        print(f"Ошибка: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
