"""Дифференциальная эволюция, метод Нелдера — Мида и их гибриды."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .models import (
    ArchiveEntry, OptimizationProblem, PointArray, RunState, Score, Solution,
    Vertex,
)

type Version = Literal[0, 1, 2, 3, 4]
type Mode = Literal["de", "nm", "hybrid"]

INITIAL_POPULATION_SIZE = 48
ARCHIVE_CELLS_PER_AXIS = 12
SIMPLEX_TOLERANCE = 1e-13
V4_DE_PERCENT = 12


@dataclass(frozen=True)
class OptimizationSolver:
    """Настройки решателя, общие для независимых запусков.

    :param max_nfe: Максимальное число вычислений цели за запуск.
    :param seed: Начальное состояние генератора для воспроизводимого запуска.
    :param mode: Отдельный метод DE, NM или гибрид.
    :param version: Номер гибрида от 0 до 4.
    :param de_budget: Экспериментальный лимит фазы DE в гибриде.
    """

    max_nfe: int = 10000
    seed: int | None = None
    mode: Mode = "hybrid"
    version: Version = 0
    de_budget: int | None = None

    def solve(self, problem: OptimizationProblem) -> Solution:
        """Решает задачу с новым генератором и пустой историей."""
        if self.max_nfe < 1:
            raise ValueError("Expected increasing bounds and a positive budget")
        lower, upper = np.asarray(problem.bounds, dtype=float).T
        state = RunState(
            problem.objective, problem.constraints or (), lower, upper - lower,
            np.random.default_rng(self.seed),
        )
        if self.mode == "de":
            _differential_evolution(state, self.max_nfe, self.max_nfe, 0)
        elif self.mode == "nm":
            _nelder_mead(
                state, 0, self.max_nfe, point=state.rng.random(2), step=0.08,
            )
        else:
            _hybrid(state, self.max_nfe, self.version, de_budget=self.de_budget)
        return state.solution()


def _select_parents(
    rng: np.random.Generator, count: int, population_size: int,
    version: Version,
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.intp]]:
    """Выбирает трёх разных родителей, исключая текущую целевую точку."""
    if version in (0, 4):
        # v0 и v4 используют один и тот же порядок случайных выборок.
        keys = rng.random((count, population_size))
        keys[np.arange(count), np.arange(count)] = np.inf
        first, second, third = np.argsort(keys, axis=1)[:, :3].T
        return first, second, third
    # Каждый ранг преобразуется в индекс с учётом исключённых родителей.
    target_indices = np.arange(count)
    first, second, third = rng.integers(
        [population_size - 1, population_size - 2, population_size - 3],
        size=(count, 3),
    ).T
    first += first >= target_indices
    left = np.minimum(first, target_indices)
    right = np.maximum(first, target_indices)
    second += second >= left
    second += second >= right
    third += third >= np.minimum(left, second)
    third += third >= np.clip(second, left, right)
    third += third >= np.maximum(right, second)
    return first, second, third


def _trial_batch(
    rng: np.random.Generator, population: PointArray, scores: list[Score],
    count: int, version: Version, mean_factor: float, mean_crossover: float,
) -> tuple[PointArray, PointArray | None, float | PointArray]:
    """Строит пробы по текущему поколению до обновления популяции."""
    population_size = len(population)
    first_parent, second_parent, third_parent = _select_parents(
        rng, count, population_size, version,
    )
    difference = population[second_parent] - population[third_parent]
    if version in (0, 1, 4):
        factors = None
        crossover = 0.9
        mutant = population[first_parent] + rng.uniform(0.5, 1.0) * difference
    else:
        ranking = sorted(range(population_size), key=scores.__getitem__)
        elite = population[ranking[:max(2, round(population_size * 0.2))]]
        leaders = elite[rng.integers(len(elite), size=count)]
        factors = mean_factor + 0.1 * rng.standard_cauchy(count)
        while (bad := factors <= 0).any():
            factors[bad] = mean_factor + 0.1 * rng.standard_cauchy(bad.sum())
        factors = np.minimum(factors, 1.0)
        crossover = rng.normal(mean_crossover, 0.1, (count, 1)).clip(0, 1)
        targets = population[:count]
        base = targets + factors[:, None] * (leaders - targets)
        explore = rng.random(count) < 0.2
        base[explore] = population[first_parent[explore]]
        mutant = base + factors[:, None] * difference
    mutant = 1.0 - np.abs(mutant % 2.0 - 1.0)
    mask = rng.random((count, 2)) < crossover
    mask[np.arange(count), rng.integers(2, size=count)] = True
    return np.where(mask, mutant, population[:count]), factors, crossover


def _remember(
    archive: dict[tuple[int, int], ArchiveEntry], point: PointArray, score: Score,
) -> None:
    """Сохраняет копию лучшей точки в ячейке нормированного пространства."""
    column, row = (point * ARCHIVE_CELLS_PER_AXIS).astype(int)
    cell = (int(column), int(row))
    if cell not in archive or score < archive[cell][0]:
        archive[cell] = (score, point.copy())


def _visit_simplex(
    state: RunState, population: PointArray, scores: list[Score],
    archive: dict[tuple[int, int], ArchiveEntry], evaluation_limit: int,
    max_nfe: int,
) -> None:
    """В v3 временно переключается на NM и обновляет лидера популяции."""
    state.switches.append(state.nfe)
    leader_index = min(range(len(population)), key=scores.__getitem__)
    stop = min(evaluation_limit - 1, state.nfe + max(3, max_nfe // 20))
    step = max(1e-5, 0.3 * population.std(0).max())
    result = _nelder_mead(
        state, 3, stop, point=population[leader_index], step=step,
        known=scores[leader_index], neighbors=population,
    )
    score, x, y = result[0]
    if score < scores[leader_index]:
        population[leader_index] = (x, y)
        scores[leader_index] = score
        _remember(archive, population[leader_index], score)
    state.switches.append(state.nfe)


def _differential_evolution(
    state: RunState, evaluation_limit: int, max_nfe: int, version: Version,
) -> list[ArchiveEntry]:
    """Выполняет глобальную фазу и возвращает архив по возрастанию оценки."""
    rng = state.rng
    population_size = min(INITIAL_POPULATION_SIZE, evaluation_limit)
    ranks = np.column_stack([
        rng.permutation(population_size), rng.permutation(population_size),
    ])
    population = (ranks + rng.random((population_size, 2))) / population_size
    scores = [state.evaluate(point) for point in population]
    archive: dict[tuple[int, int], ArchiveEntry] = {}
    for point, score in zip(population, scores):
        _remember(archive, point, score)
    mean_factor, mean_crossover = 0.5, 0.8
    stale = visits = 0
    while population_size >= 4 and state.nfe < evaluation_limit:
        previous = state.best
        count = min(population_size, evaluation_limit - state.nfe)
        trials, factors, crossover = _trial_batch(
            rng, population, scores, count, version, mean_factor, mean_crossover,
        )
        successes: list[int] = []
        physical = None if version == 0 else state.lower + state.width * trials
        for target_index, trial_point in enumerate(trials):
            physical_point = None if physical is None else physical[target_index]
            score = state.evaluate(trial_point, physical_point)
            if factors is not None and score < scores[target_index]:
                successes.append(target_index)
            if score <= scores[target_index]:
                population[target_index], scores[target_index] = trial_point, score
                _remember(archive, trial_point, score)
        if factors is None:
            continue
        if successes:
            assert isinstance(crossover, np.ndarray)
            good = factors[successes]
            mean_factor = 0.9 * mean_factor + 0.1 * (good @ good) / good.sum()
            mean_crossover = 0.9 * mean_crossover + 0.1 * crossover[successes].mean()
        next_size = max(
            12, round(INITIAL_POPULATION_SIZE - 36 * state.nfe / evaluation_limit),
        )
        if population_size > next_size:
            keep = sorted(range(population_size), key=scores.__getitem__)[:next_size]
            population = population[keep]
            scores = [scores[target_index] for target_index in keep]
            population_size = next_size
        stale = stale + 1 if state.best == previous else 0
        if (
            version == 3 and visits < 4 and state.nfe >= max_nfe // 4
            and state.nfe + 3 < evaluation_limit
            and (stale >= 8 or population.std(0).max() < 0.01)
        ):
            _visit_simplex(
                state, population, scores, archive, evaluation_limit, max_nfe,
            )
            visits += 1
            stale = 0
    return sorted(archive.values(), key=lambda entry: entry[0])


def _oriented_vertices(
    point: PointArray, neighbors: PointArray, step: float,
) -> PointArray | None:
    """Ориентирует симплекс по главным осям ближайших точек."""
    offsets = neighbors - point
    distances = np.sum(offsets ** 2, axis=1)
    local = offsets[np.argsort(distances)[:8]]
    values, axes = np.linalg.eigh(local.T @ local)
    ratio = np.sqrt(max(0, values[0]) / max(values[1], 1e-30))
    edges = axes.T * np.array([[step * max(0.02, ratio)], [step]])
    edges[np.any((point + edges < 0) | (point + edges > 1), axis=1)] *= -1
    vertices = np.clip(point + edges, 0, 1)
    if abs(np.linalg.det(vertices - point)) < step ** 2 * 1e-5:
        return None
    return vertices


def _vertex(state: RunState, x: float, y: float) -> Vertex:
    """Ограничивает координаты единичным квадратом и оценивает вершину."""
    point = np.array([min(1.0, max(0.0, x)), min(1.0, max(0.0, y))])
    return state.evaluate(point), float(point[0]), float(point[1])


def _vertex_score(vertex: Vertex) -> Score:
    """Возвращает оценку вершины для устойчивой сортировки."""
    return vertex[0]


def _initial_simplex(
    state: RunState, point: PointArray, step: float, stop: int,
    known: Score | None, neighbors: PointArray | None,
) -> list[Vertex]:
    """Строит симплекс и использует готовую оценку стартовой точки."""
    x, y = map(float, point)
    simplex = [(known if known is not None else state.evaluate(point), x, y)]
    vertices: Sequence[Sequence[float]] | PointArray | None = None
    if neighbors is not None:
        vertices = _oriented_vertices(point, neighbors, step)
    if vertices is None:
        vertices = [
            (x + (step if x + step <= 1 else -step), y),
            (x, y + (step if y + step <= 1 else -step)),
        ]
    for vertex_x, vertex_y in vertices:
        if state.nfe < stop:
            simplex.append(_vertex(state, vertex_x, vertex_y))
    return simplex


def _nelder_mead(
    state: RunState, version: Version, stop: int, *,
    point: PointArray | None = None, step: float | None = None,
    known: Score | None = None, simplex: list[Vertex] | None = None,
    neighbors: PointArray | None = None,
) -> list[Vertex]:
    """Выполняет шаги Нелдера — Мида с заданным пределом оценок."""
    if simplex is None:
        assert point is not None and step is not None
        simplex = _initial_simplex(state, point, step, stop, known, neighbors)

    # v0 при равной оценке учитывает координаты, v1–v4 сохраняют порядок.
    order = None if version == 0 else _vertex_score
    while len(simplex) == 3 and state.nfe < stop:
        simplex.sort(key=order)
        first, second, worst = simplex
        _, x, y = first
        _, worst_x, worst_y = worst
        diameter = max(abs(x - vx) + abs(y - vy) for _, vx, vy in simplex)
        if diameter < SIMPLEX_TOLERANCE:
            break
        centroid_x, centroid_y = (x + second[1]) / 2, (y + second[2]) / 2
        reflected = _vertex(state, 2 * centroid_x - worst_x, 2 * centroid_y - worst_y)
        if reflected[0] < first[0]:
            simplex[2] = reflected
            if state.nfe < stop:
                expanded = _vertex(
                    state, 3 * centroid_x - 2 * worst_x, 3 * centroid_y - 2 * worst_y,
                )
                if expanded[0] < reflected[0]:
                    simplex[2] = expanded
        elif reflected[0] < second[0]:
            simplex[2] = reflected
        elif state.nfe < stop:
            outside = reflected[0] < worst[0]
            anchor = min(reflected, worst) if version == 0 else (
                reflected if outside else worst
            )
            contracted = _vertex(
                state, (centroid_x + anchor[1]) / 2, (centroid_y + anchor[2]) / 2,
            )
            if contracted[0] < anchor[0] or (
                version != 0 and outside and contracted[0] == anchor[0]
            ):
                simplex[2] = contracted
            else:
                for vertex_index in (1, 2):
                    if state.nfe < stop:
                        _, vertex_x, vertex_y = simplex[vertex_index]
                        simplex[vertex_index] = _vertex(
                            state, (x + vertex_x) / 2, (y + vertex_y) / 2,
                        )
    return sorted(simplex, key=order)


def _refine_valley(
    state: RunState, simplexes: Sequence[list[Vertex]], max_nfe: int,
) -> None:
    """Уточняет минимум в параметре аппроксимированной долины."""
    # Квадратичная аппроксимация проходит через лучший локальный минимум.
    minima = sorted((vertices[0] for vertices in simplexes), key=_vertex_score)
    points = np.array([v[1:] for v in minima])
    axis = int(np.argmax(np.ptp(points, axis=0)))
    offsets = points - points[0]
    u, v = offsets[:, axis], offsets[:, 1 - axis]
    if np.ptp(u) < 0.05:
        return
    design = np.column_stack((u, u * u))
    coefficients, _, rank, singular = np.linalg.lstsq(design, v, rcond=None)
    if rank < 2 or singular[-1] < 1e-4 * singular[0]:
        return
    if np.max(np.abs(design @ coefficients - v)) > 1e-6:
        return
    slope, curvature = coefficients
    origin = points[0]

    def along(t: float) -> Score:
        """Оценивает допустимую точку подобранной кривой."""
        point = origin.copy()
        point[axis] += t
        point[1 - axis] += t * (slope + curvature * t)
        if (point < 0).any() or (point > 1).any():
            return (float("inf"), float("inf"))
        return state.evaluate(point)

    # Одномерный Нелдер — Мид в параметре подобранной кривой.
    left = (minima[0][0], 0.0)
    step = min(0.025, np.ptp(u) / 4)
    right = (along(step), step)
    for _ in range(80):
        if state.nfe >= max_nfe:
            break
        if right[0] < left[0]:
            left, right = right, left
        delta = left[1] - right[1]
        if abs(delta) < 1e-10:
            break
        reflected = left[1] + delta
        trial = (along(reflected), reflected)
        if state.nfe >= max_nfe:
            break
        if trial[0] < left[0]:
            expanded = left[1] + 2 * delta
            right = min(trial, (along(expanded), expanded))
        else:
            anchor = min(trial, right)
            middle = (left[1] + anchor[1]) / 2
            right = (along(middle), middle)


def _hybrid(
    state: RunState, max_nfe: int, version: Version, *, de_budget: int | None = None,
) -> None:
    """Распределяет бюджет между глобальным поиском и локальными заходами."""
    de_percent = {3: 70, 4: V4_DE_PERCENT}.get(version, 60)
    de_limit = max(1, max_nfe * de_percent // 100) if de_budget is None else de_budget
    if not 1 <= de_limit <= max_nfe:
        raise ValueError("DE budget must be within the total evaluation budget")
    archive = _differential_evolution(state, de_limit, max_nfe, version)
    neighbors = np.array([p for _, p in archive]) if version == 3 else None
    candidates = []
    for score, point in archive:
        if all(np.linalg.norm(point - other) >= 0.08 for _, other in candidates):
            candidates.append((score, point))
        if len(candidates) == 4:
            break
    if state.nfe < max_nfe:
        state.switches.append(state.nfe)
    simplexes = []
    for score, point in candidates:
        if state.nfe < max_nfe:
            stop = min(max_nfe, state.nfe + max(1, max_nfe // 20))
            simplexes.append(
                _nelder_mead(
                    state, version, stop, point=point, step=0.025,
                    known=score, neighbors=neighbors,
                )
            )
    if simplexes and state.nfe < max_nfe:
        winner = min(simplexes, key=lambda vertices: vertices[0][0])
        winner = _nelder_mead(state, version, max_nfe, simplex=winner)
        if version == 4 and len(simplexes) == 4 and state.nfe < max_nfe:
            _refine_valley(state, simplexes, max_nfe)
            if state.best < winner[0][0]:
                assert state.best_point is not None
                x, y = (state.best_point - state.lower) / state.width
                winner = [(state.best, x, y)]
        for step in (0.01, 0.003, 0.001):
            if state.nfe >= max_nfe:
                break
            score, x, y = winner[0]
            winner = _nelder_mead(
                state, version, max_nfe, point=np.array([x, y]), step=step,
                known=score, neighbors=neighbors,
            )
