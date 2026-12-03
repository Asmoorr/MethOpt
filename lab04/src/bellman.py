from collections.abc import Iterable
from fractions import Fraction
from time import perf_counter

from models import AllocationProblem, PlanStep, Solution, State, Step, Transition


class BellmanSolver:
    """Распределяет ресурс обратным расчётом и прямым проходом."""

    def solve(self, problem: AllocationProblem) -> Solution:
        """Находит глобальный оптимум по конечной таблице состояний.

        :param problem: Ресурс, таблицы вкладов и допустимые выделения
        :return: Статус, план, значение цели и снимки вычислений
        """
        started = perf_counter()
        history = self._calculate_table(problem)
        initial = history[-1]

        if initial.value is None:
            return Solution("infeasible", None, None, history, (), perf_counter() - started)

        plan = self._restore_plan(history, initial.state, len(problem.stages))
        allocation = tuple(step.transition.allocation for step in plan)
        return Solution("optimal", initial.value, allocation, history, plan, perf_counter() - started)

    def _calculate_table(self, problem: AllocationProblem) -> tuple[Step, ...]:
        """Считает этапы с последнего до начального состояния."""
        bounds = problem.active_bounds
        active_counts = range(bounds[1] + 1) if bounds is not None else range(1)
        minimum_active = bounds[0] if bounds is not None else 0
        # После последнего этапа весь ресурс должен быть израсходован.
        next_values = {State(0, active): Fraction(0)
                       for active in active_counts if active >= minimum_active}
        history: list[Step] = []
        select = max if problem.sense == "max" else min

        for number in range(len(problem.stages), 0, -1):
            stage = problem.stages[number - 1]
            assert stage.allowed is not None
            # Десятичные табличные вклады сравниваем точно, без допуска для ничьих.
            rewards = {}
            for u in stage.allowed:
                value = stage.rewards[u]
                rewards[u] = Fraction(str(value) if isinstance(value, float) else value)
            states = (
                (State(problem.resource),)
                if number == 1
                else (State(s, active) for s in range(problem.resource + 1) for active in active_counts)
            )
            current_values: dict[State, Fraction] = {}

            for state in states:
                allocations: Iterable[int] = rewards
                # Последнее направление получает весь остаток или делает состояние недопустимым.
                if number == len(problem.stages):
                    allocations = (state.remaining,) if state.remaining in rewards else ()

                transitions = tuple(
                    self._evaluate_transition(state, u, rewards[u], next_values, bounds is not None)
                    for u in allocations if u <= state.remaining
                )
                totals = (item.total for item in transitions if item.total is not None)
                value = select(totals, default=None)
                optimal_allocations = tuple(
                    item.allocation for item in transitions if value is not None and item.total == value
                )

                if value is not None:
                    current_values[state] = value
                history.append(Step(number, state, transitions, value, optimal_allocations))

            next_values = current_values

        return tuple(history)

    @staticmethod
    def _evaluate_transition(
        state: State, allocation: int, reward: Fraction,
        next_values: dict[State, Fraction], track_active: bool,
    ) -> Transition:
        """Подставляет выделение в правую часть формулы Беллмана."""
        next_state = State(
            state.remaining - allocation,
            state.active + int(track_active and allocation > 0),
        )
        continuation = next_values.get(next_state)
        total = reward + continuation if continuation is not None else None
        return Transition(allocation, reward, next_state, continuation, total)

    @staticmethod
    def _restore_plan(
        history: tuple[Step, ...], initial: State, stage_count: int,
    ) -> tuple[PlanStep, ...]:
        """Восстанавливает один оптимальный план по сохранённым переходам."""
        steps = {(step.number, step.state): step for step in history}
        state = initial
        plan = []

        for number in range(1, stage_count + 1):
            step = steps[number, state]
            # При равенстве оптимумов выбираем наименьшее выделение на текущем этапе.
            allocation = step.optimal_allocations[0]
            transition = next(item for item in step.transitions if item.allocation == allocation)
            plan.append(PlanStep(number, state, transition))
            state = transition.next_state

        return tuple(plan)
