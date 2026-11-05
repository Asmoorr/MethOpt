from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

from expression import Expression, make_variables
from models import OptimizationProblem


@dataclass(frozen=True)
class Settings:
    """Постановка задачи из .env

    :param variables: Имена переменных через запятую
    :param function: Запись целевой функции
    :param constraints: Выражения g_i через точку с запятой
    """

    variables: str
    function: str
    constraints: str

    @classmethod
    def read(cls, path: Path) -> "Settings":
        """Читает обязательные настройки

        :param path: Путь к .env
        :return: Строковые настройки задачи
        """
        if not path.is_file():
            raise ValueError(f"Нет {path}. Скопируйте lab03/.env.example в lab03/.env.")

        values = dotenv_values(path, encoding="utf-8-sig", interpolate=False)
        keys = ("VARIABLES", "FUNCTION", "CONSTRAINTS")
        missing = [key for key in keys if not (values.get(key) or "").strip()]

        if missing:
            raise ValueError("Не заданы параметры: " + ", ".join(missing))

        return cls(*(values[key] for key in keys))

    def make_problem(self) -> OptimizationProblem:
        """Разбирает выражения в общей системе переменных

        :return: Проверенная постановка задачи
        """
        variables = make_variables([name.strip() for name in self.variables.split(",")])
        reader = Expression(variables)
        constraints = tuple(reader.read(part) for part in self.constraints.split(";"))

        return OptimizationProblem(variables, reader.read(self.function), constraints)
