import ast
import keyword

import sympy as sp


FUNCTIONS = {name: getattr(sp, name) for name in (
    "sin", "cos", "tan", "exp", "log", "sqrt", "sinh", "cosh", "tanh"
)}
CONSTANTS = {"pi": sp.pi, "e": sp.E}
OPERATIONS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)


def make_variables(names: list[str]) -> tuple[sp.Symbol, ...]:
    """Создаёт различные вещественные переменные

    :param names: Имена переменных без имён функций и констант
    :return: Упорядоченные символы задачи
    """
    reserved = {*FUNCTIONS, *CONSTANTS}

    if not names or len(set(names)) != len(names):
        raise ValueError("Укажите непустой список различных переменных.")

    if any(not name.isidentifier() or keyword.iskeyword(name)
           or name in reserved or name.startswith("_") for name in names):
        raise ValueError("Недопустимое или зарезервированное имя переменной.")

    return tuple(sp.Symbol(name, real=True) for name in names)


class Expression:
    """Разбор математической записи через разрешённые узлы AST без eval"""

    def __init__(self, variables: tuple[sp.Symbol, ...]):
        """Сохраняет доступные имена

        :param variables: Переменные исходной задачи
        :return: None
        """
        self.names = {**CONSTANTS, **{str(value): value for value in variables}}

    def read(self, source: str) -> sp.Expr:
        """Преобразует строку в символьное выражение

        :param source: Арифметика, переменные и вызовы разрешённых функций
        :return: Выражение SymPy
        """
        if not source.strip() or len(source) > 1000:
            raise ValueError("Выражение должно содержать от 1 до 1000 символов.")

        try:
            return self._convert(ast.parse(source.strip(), mode="eval").body)
        except (SyntaxError, RecursionError, ArithmeticError) as error:
            raise ValueError(f"Некорректное выражение: {source}") from error

    def _convert(self, node: ast.AST) -> sp.Expr:
        """Восстанавливает только разрешённые математические операции

        :param node: Узел синтаксического дерева
        :return: Символьная часть выражения
        """
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return sp.Rational(str(node.value))

        if isinstance(node, ast.Name) and node.id in self.names:
            return self.names[node.id]

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = self._convert(node.operand)
            return -value if isinstance(node.op, ast.USub) else value

        if isinstance(node, ast.BinOp) and isinstance(node.op, OPERATIONS):
            left, right = self._convert(node.left), self._convert(node.right)

            # Сохраняем исходные знаменатели: x/x не должен стать 1 в точке x=0.
            if isinstance(node.op, ast.Add):
                return sp.Add(left, right, evaluate=False)

            if isinstance(node.op, ast.Sub):
                return sp.Add(left, sp.Mul(-1, right, evaluate=False), evaluate=False)

            if isinstance(node.op, ast.Mult):
                return sp.Mul(left, right, evaluate=False)

            if isinstance(node.op, ast.Div):
                return sp.Mul(left, sp.Pow(right, -1, evaluate=False), evaluate=False)

            return sp.Pow(left, right, evaluate=False)

        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in FUNCTIONS and len(node.args) == 1 and not node.keywords):
            return FUNCTIONS[node.func.id](self._convert(node.args[0]), evaluate=False)

        raise ValueError("Разрешены числа, переменные, + - * / ** и математические функции.")
