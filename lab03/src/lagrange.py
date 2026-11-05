from itertools import combinations
from time import perf_counter

import sympy as sp

from models import Candidate, OptimizationProblem, Solution, Step


class LagrangeSolver:
    """Метод Лагранжа с отдельным поиском нерегулярных точек"""

    @staticmethod
    def _solve_system(equations, variables, label, unresolved):
        """Получает конечные решения алгебраической системы

        :param equations: Левые части равенств
        :param variables: Неизвестные системы
        :param label: Название системы для диагностики
        :param unresolved: Список неразобранных результатов
        :return: Найденные кортежи, включая параметрические
        """
        try:
            equations = [sp.expand(eq) for eq in equations]

            if all(eq == 0 for eq in equations):
                return [tuple(variables)]

            if all(eq.is_polynomial(*variables) for eq in equations):
                # solve сохраняет отдельные ветви с нулевыми координатами и
                # свободными множителями в вырожденных полиномиальных системах.
                answers = sp.solve(equations, variables, dict=True)
                roots = sp.FiniteSet(*(sp.Tuple(*(answer.get(v, v) for v in variables))
                                       for answer in answers))
            else:
                roots = sp.nonlinsolve(equations, variables)
        except (NotImplementedError, ValueError, TypeError, ZeroDivisionError, sp.PolynomialError) as error:
            unresolved.append(f"{label}: система не решена ({error}).")
            return []

        if roots is sp.S.EmptySet:
            return []

        if not isinstance(roots, sp.FiniteSet):
            unresolved.append(f"{label}: {roots}")
            return []

        return sorted(roots, key=sp.default_sort_key)

    @staticmethod
    def _point_state(point):
        """Проверяет вещественность и конечность координат

        :param point: Кортеж выражений
        :return: real, excluded или unresolved
        """
        if any(not isinstance(value, sp.Expr) for value in point):
            return "unresolved"

        if any(value.is_real is False or value.is_finite is False for value in point):
            return "excluded"

        if any(value.free_symbols or value.is_real is not True
               or value.is_finite is not True for value in point):
            return "unresolved"

        return "real"

    @staticmethod
    def _classify(problem, point, multipliers, symbols, lagrangian, jacobian):
        """Исследует Гессиан Лагранжа на касательном пространстве

        :param problem: Исходная задача
        :param point: Регулярная точка
        :param multipliers: Найденные множители
        :param symbols: Символы множителей
        :param lagrangian: Функция Лагранжа
        :param jacobian: Якобиан ограничений
        :return: Тип точки, пояснение и матрица второй вариации
        """
        substitution = dict(zip((*problem.variables, *symbols), (*point, *multipliers)))
        tangent = jacobian.subs(substitution).nullspace()

        if not tangent:
            return "isolated", "Нулевое касательное пространство: изолированная допустимая точка.", None

        basis = sp.Matrix.hstack(*tangent)
        hessian = sp.hessian(lagrangian, problem.variables).subs(substitution)

        if any(value.is_real is not True or value.is_finite is not True for value in hessian):
            return "undetermined", "Вторые производные не являются конечными вещественными числами.", None

        reduced = sp.simplify(basis.T * hessian * basis)

        if reduced.is_positive_definite is True:
            return "minimum", "Форма положительно определена.", reduced

        if reduced.is_negative_definite is True:
            return "maximum", "Форма отрицательно определена.", reduced

        eigenvalues = reduced.eigenvals()

        if (any(value.is_positive is True for value in eigenvalues)
                and any(value.is_negative is True for value in eigenvalues)):
            return "saddle", "Форма принимает оба знака.", reduced

        return "undetermined", "Условий второго порядка недостаточно.", reduced

    def solve(self, problem: OptimizationProblem) -> Solution:
        """Строит и исследует систему без готового условного оптимизатора

        :param problem: Функция и ограничения g_i = 0
        :return: Точки, этапы и явные ограничения символьного разбора
        """
        started = perf_counter()
        variables = problem.variables
        constraints = problem.constraints
        count = len(constraints)
        jacobian = sp.Matrix(constraints).jacobian(variables)
        history, unresolved, candidates = [], [], []

        history.append(Step("Исходная задача", (
            "Переменные:", sp.Tuple(*variables),
            sp.Eq(sp.Symbol("f"), sp.simplify(problem.function), evaluate=False),
            "Ограничения gᵢ = 0:",
            *(sp.Eq(sp.Symbol(f"g_{i}"), sp.simplify(value), evaluate=False)
              for i, value in enumerate(constraints, 1)),
        )))

        # Ранг меньше m тогда и только тогда, когда все миноры порядка m равны нулю.
        minors = [sp.factor(jacobian[:, list(columns)].det())
                  for columns in combinations(range(len(variables)), count)]

        history.append(Step("Нерегулярные точки", (
            "Якобиан ограничений:",
            sp.Eq(sp.Symbol("J_g"), jacobian, evaluate=False),
            f"Миноры порядка {count}:",
            *(sp.Eq(sp.Symbol(f"M_{i}"), value, evaluate=False)
              for i, value in enumerate(minors, 1)),
            "Решаем совместно g_i = 0 и равенство нулю всех миноров.",
        )))

        singular_roots = self._solve_system(
            [*constraints, *minors], variables, "Нерегулярные точки", unresolved,
        )

        history.append(Step("Результат поиска нерегулярных точек", (
            sp.FiniteSet(*(sp.Tuple(*root) for root in singular_roots)) if singular_roots
            else "Изолированные нерегулярные точки не найдены; неразобранные множества указаны в конце.",
        )))

        # Dummy исключает совпадение множителей с пользовательскими переменными.
        symbols = tuple(sp.Dummy(f"lambda{i}", real=True) for i in range(1, count + 1))
        lagrangian = problem.function + sum(s * g for s, g in zip(symbols, constraints))
        equations = [sp.diff(lagrangian, v) for v in (*variables, *symbols)]

        history.append(Step("Функция Лагранжа и стационарность", (
            sp.Eq(sp.Symbol("L"), sp.expand(lagrangian), evaluate=False),
            "Все частные производные приравниваются нулю:",
            *(sp.Eq(sp.Symbol(f"∂L/∂{v.name}"), sp.simplify(eq), evaluate=False)
              for v, eq in zip((*variables, *symbols), equations)),
        )))

        regular_roots = self._solve_system(
            equations, (*variables, *symbols), "Система Лагранжа", unresolved,
        )
        roots = [(tuple(root), None) for root in singular_roots]
        roots.extend((tuple(root[:len(variables)]), tuple(root[len(variables):]))
                     for root in regular_roots)

        for point, multipliers in roots:
            state = self._point_state(point)
            if state == "excluded":
                continue

            if state == "unresolved":
                unresolved.append(f"Семейство или неявная точка: {point}; множители: {multipliers}.")
                continue

            substitution = dict(zip(variables, point))

            # Проверяем области определения до упрощения составных выражений.
            domain_values = [part.subs(substitution)
                             for expression in (problem.function, *constraints)
                             for part in sp.preorder_traversal(expression)
                             if isinstance(part, (sp.Pow, sp.Function))]

            if domain_values and self._point_state(domain_values) != "real":
                unresolved.append(f"Не подтверждена вещественная область определения: {point}.")
                continue

            residuals = [sp.simplify(g.subs(substitution)) for g in constraints]

            if any(value.is_zero is False for value in residuals):
                continue

            value = sp.simplify(problem.function.subs(substitution))

            if any(r.is_zero is not True for r in residuals) or self._point_state((value,)) != "real":
                unresolved.append(f"Не удалось проверить допустимость или значение цели: {point}.")
                continue

            if any(all(sp.simplify(a - b) == 0 for a, b in zip(point, c.point)) for c in candidates):
                continue

            reduced = None

            if jacobian.subs(substitution).rank() < count:
                kind, explanation = "singular", "Ранг J_g < m; требуется отдельное исследование вдоль ограничений."
                multipliers = None
            else:
                if multipliers is None or self._point_state(multipliers) != "real":
                    unresolved.append(f"Не определены вещественные множители: {point}.")
                    continue

                stationarity = dict(zip(symbols, multipliers)) | substitution

                if any(sp.simplify(eq.subs(stationarity)).is_zero is not True for eq in equations):
                    unresolved.append(f"Не удалось проверить стационарность: {point}.")
                    continue

                try:
                    kind, explanation, reduced = self._classify(
                        problem, point, multipliers, symbols, lagrangian, jacobian,
                    )
                except (NotImplementedError, ValueError, TypeError, ZeroDivisionError) as error:
                    kind, explanation = "undetermined", f"Не удалось исследовать вторую вариацию: {error}"
                    unresolved.append(f"Классификация точки {point}: {explanation}")

            candidates.append(Candidate(point, value, multipliers, kind, explanation, reduced))

            if kind in {"singular", "undetermined"}:
                unresolved.append(f"Требуется дополнительное исследование точки {point}: {explanation}")

        candidates.sort(key=lambda candidate: sp.default_sort_key(candidate.point))
        unresolved = list(dict.fromkeys(unresolved))

        return Solution(
            "partial" if unresolved else "analyzed", candidates, history,
            unresolved, perf_counter() - started,
        )
