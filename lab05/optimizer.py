"""Bounded two-dimensional DE, Nelder–Mead and their hybrid."""

import numpy as np


def _run(f, bounds, max_nfe, seed, constraints, mode):
    limits = np.asarray(bounds, dtype=float)
    if limits.shape != (2, 2) or not np.isfinite(limits).all():
        raise ValueError("Expected two finite bounds")
    low = limits[:, 0]
    width = limits[:, 1] - low
    if (width <= 0).any() or max_nfe < 1:
        raise ValueError("Expected increasing bounds and a positive budget")
    constraints = tuple(constraints) if constraints is not None else ()
    rng = np.random.default_rng(seed)
    history, switches, trajectory = [], [], []
    best = (float("inf"), float("inf"))
    best_point = None

    def evaluate(point):
        nonlocal best, best_point
        x = low + width * point
        value = float(f(x))
        violation = sum(max(0.0, float(g(x))) for g in constraints)
        score = (violation, value)
        if best_point is None or score < best:
            best, best_point = score, x.copy()
            trajectory.append((len(history) + 1, *best_point))
        history.append(best[1] if best[0] == 0 else float("inf"))
        return score

    def de(stop):
        size = min(48, stop)
        population = (np.column_stack([rng.permutation(size), rng.permutation(size)])
                      + rng.random((size, 2))) / size
        scores = [evaluate(p) for p in population]
        archive = {}

        def remember(point, score):
            cell = tuple((point * 12).astype(int))
            if cell not in archive or score < archive[cell][0]:
                archive[cell] = (score, point.copy())

        for point, score in zip(population, scores):
            remember(point, score)
        while size >= 4 and len(history) < stop:
            count = min(size, stop - len(history))
            # Sample three distinct parents excluding the current target.
            keys = rng.random((count, size))
            keys[np.arange(count), np.arange(count)] = np.inf
            a, b, c = np.argsort(keys, axis=1)[:, :3].T
            factor = rng.uniform(0.5, 1.0)
            mutant = population[a] + factor * (population[b] - population[c])
            mutant = 1.0 - np.abs(mutant % 2.0 - 1.0)
            mask = rng.random((count, 2)) < 0.9
            mask[np.arange(count), rng.integers(2, size=count)] = True
            trials = np.where(mask, mutant, population[:count])
            for i, point in enumerate(trials):
                score = evaluate(point)
                if score <= scores[i]:
                    population[i], scores[i] = point, score
                    remember(point, score)
        return sorted(archive.values(), key=lambda entry: entry[0])

    def nm(point, step, stop, known=None, simplex=None):
        def vertex(x, y):
            point = np.array([min(1.0, max(0.0, x)), min(1.0, max(0.0, y))])
            return evaluate(point), float(point[0]), float(point[1])

        if simplex is None:
            x, y = map(float, point)
            simplex = [(known if known is not None else evaluate(point), x, y)]
            for a, b in [(x + (step if x + step <= 1 else -step), y),
                         (x, y + (step if y + step <= 1 else -step))]:
                if len(history) < stop:
                    simplex.append(vertex(a, b))
        while len(simplex) == 3 and len(history) < stop:
            simplex.sort()
            first, second, worst = simplex
            _, x, y = first
            _, wx, wy = worst
            if max(abs(x - v[1]) + abs(y - v[2]) for v in simplex) < 1e-13:
                break
            mx, my = (x + second[1]) / 2, (y + second[2]) / 2
            reflected = vertex(2 * mx - wx, 2 * my - wy)
            if reflected[0] < first[0]:
                simplex[2] = reflected
                if len(history) < stop:
                    expanded = vertex(3 * mx - 2 * wx, 3 * my - 2 * wy)
                    if expanded[0] < reflected[0]:
                        simplex[2] = expanded
            elif reflected[0] < second[0]:
                simplex[2] = reflected
            elif len(history) < stop:
                anchor = min(reflected, worst)
                contracted = vertex((mx + anchor[1]) / 2, (my + anchor[2]) / 2)
                if contracted[0] < anchor[0]:
                    simplex[2] = contracted
                else:
                    for i in (1, 2):
                        if len(history) < stop:
                            simplex[i] = vertex((x + simplex[i][1]) / 2,
                                                (y + simplex[i][2]) / 2)
        return sorted(simplex)

    if mode == "de":
        de(max_nfe)
    elif mode == "nm":
        nm(rng.random(2), 0.08, max_nfe)
    else:
        archive = de(max(1, int(max_nfe * 0.6)))
        candidates = []
        for score, point in archive:
            if all(np.linalg.norm(point - other) >= 0.08 for _, other in candidates):
                candidates.append((score, point))
            if len(candidates) == 4:
                break
        if len(history) < max_nfe:
            switches.append(len(history))
        simplexes = []
        for score, point in candidates:
            if len(history) < max_nfe:
                stop = min(max_nfe, len(history) + max(1, max_nfe // 20))
                simplexes.append(nm(point, 0.025, stop, score))
        if simplexes and len(history) < max_nfe:
            winner = min(simplexes, key=lambda vertices: vertices[0][0])
            winner = nm(None, None, max_nfe, simplex=winner)
            for step in (0.01, 0.003, 0.001):
                if len(history) >= max_nfe:
                    break
                score, x, y = winner[0]
                winner = nm(np.array([x, y]), step, max_nfe, score)
    return dict(x=best_point, f=best[1], nfe=len(history), history=history,
                switches=switches, trajectory=trajectory, feasible=best[0] == 0)


def optimize(f, bounds, max_nfe=10000, seed=None, constraints=None, **params):
    """Run the DE–Nelder–Mead hybrid with one shared objective budget."""
    return _run(f, bounds, max_nfe, seed, constraints, "hybrid")


def optimize_de(f, bounds, max_nfe=10000, seed=None, constraints=None):
    return _run(f, bounds, max_nfe, seed, constraints, "de")


def optimize_nm(f, bounds, max_nfe=10000, seed=None, constraints=None):
    return _run(f, bounds, max_nfe, seed, constraints, "nm")
