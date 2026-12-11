"""
Imaginary-time BARK and SKQD on a sparse Hamiltonian H (scipy CSR, 2^N x 2^N).

Both protocols grow a pool of basis states. The quality of a pool of K states
is the fidelity of the lowest eigenspace of H projected onto it with the
exact ground state (that of the lowest eigenvector, unless it is degenerate).

Both are machine-independent up to round-off: scores within TIE_TOLERANCE of
the best count as tied and are decided by a fixed order, and every SKQD run
draws its shots from a generator of its own.
"""
import heapq

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components

DEFAULT_TAU = 0.3
SKQD_T_VALUES = (0.02, 0.05, 0.15, 0.5, 1.5, 4.0, 10.0)
SKQD_SHOT_VALUES = (10, 30, 100, 300, 1000)
SKQD_MAX_ITERATIONS = 10_000    # cap on the applications of U(t) in one run
CONVERGED_INFIDELITY = 1e-14    # an SKQD run stops once it is exact
TRAJECTORY_BLOCK = 64           # time steps evaluated per matrix product
# Scores closer than this, relative to the better one, are equal. Mathematically
# equal scores, frequent in symmetric Hamiltonians, differ by a few ulps in an
# order that depends on the machine. In the Heisenberg study (N = 6 to 12) the
# spread of equal BARK weights stays below 1e-13, different ones differ by > 1e-6.
TIE_TOLERANCE = 1e-10
# The t that SKQD.optimize extrapolates between grid points is rounded to this
# many significant digits: the parabola amplifies round-off to ~1e-12 in t, and
# a t different in its last digits can flip a draw.
REFINED_T_DIGITS = 3


def subspace_fidelity(H, pool: np.ndarray, ground_state: np.ndarray) -> float:
    """
    ||P g||^2, g the ground state on the pool and P the projector onto the
    lowest eigenspace of H projected onto the pool: eigenvalues within
    TIE_TOLERANCE * max(1, |E_0|) of the lowest, E_0. For a degenerate E_0 any
    single eigenvector would be an arbitrary, machine-dependent choice.
    """
    block, target = H[pool][:, pool].toarray(), ground_state[pool]
    size = block.shape[0]
    count = min(2, size)
    while True:
        if size < 3:
            values, vectors = eigh(block)
        else:
            values, vectors = eigh(block, check_finite=False,
                                   subset_by_index=[0, count - 1], driver="evr")
        degenerate = values - values[0] <= TIE_TOLERANCE * max(1.0, abs(values[0]))
        if not degenerate[-1] or values.size == size:
            break
        count = min(2 * count, size)
    return float(np.sum(np.abs(vectors[:, degenerate].conj().T @ target) ** 2))


def pop_best(queue: list, memory: dict):
    """
    Remove the best candidate from memory and return it as (key, state). queue
    is a heap of (key, state), lower is better, valid while memory[state] == key.
    Keys within TIE_TOLERANCE of the lowest count as tied: the smallest state wins.
    """
    tied = []
    while queue:
        key, state = heapq.heappop(queue)
        if memory.get(state) != key:
            continue                                    # outdated entry
        if tied and key - tied[0][0] > TIE_TOLERANCE * abs(tied[0][0]):
            heapq.heappush(queue, (key, state))
            break
        tied.append((key, state))
    if not tied:
        return None
    best = min(tied, key=lambda entry: entry[1])
    for entry in tied:
        if entry is not best:
            heapq.heappush(queue, entry)
    del memory[best[1]]
    return best


def fidelity_at_budget(pool_sizes, fidelities, budgets) -> np.ndarray:
    """The fidelity at the last recorded pool size not exceeding each budget (0 before)."""
    pool_sizes, fidelities = np.asarray(pool_sizes), np.asarray(fidelities)
    if pool_sizes.size == 0:
        return np.zeros_like(np.asarray(budgets, dtype=float))
    reached = np.searchsorted(pool_sizes, budgets, side="right")
    return np.where(reached > 0, fidelities[np.maximum(reached - 1, 0)], 0.0)


# --------------------------------------------------------------------------- #
# Imaginary-time BARK
# --------------------------------------------------------------------------- #

def imaginary_time_weights(diagonal, couplings, anchor_energy, tau):
    """
    Weight q(x) a candidate x receives when the anchor and x, as a two-level
    system with detuning Delta = H_xx - E_anchor and coupling beta = 2|H_xl|,
    are evolved for imaginary time tau.
    """
    beta = 2.0 * np.abs(couplings)
    delta = diagonal - anchor_energy
    omega = np.sqrt(delta ** 2 + beta ** 2)
    t = np.tanh(0.5 * tau * omega)
    numerator = (beta * t) ** 2
    return numerator / ((omega + t * delta) ** 2 + numerator)


def bark_pool(H, initial_state: int, max_pool_size: int, tau: float = DEFAULT_TAU) -> np.ndarray:
    """
    The pool of imaginary-time BARK, in the order its states are added.

    Every neighbour x of the last pooled state l (H_xl != 0, x not pooled) is
    weighted with q(x), anchored at the lowest diagonal entry of the pool, and
    its memory updated to C(x) = max(C(x), q(x)). The state of largest C(x) is
    pooled next, ties to the smallest state. The run stops at max_pool_size or
    when no candidate is left.
    """
    diagonal = np.real(H.diagonal())
    pool = [int(initial_state)]
    pooled = {int(initial_state)}
    anchor_energy = float(diagonal[initial_state])
    memory, queue = {}, []          # -C(x), and a heap of (-C(x), x)
    last = int(initial_state)
    while len(pool) < max_pool_size:
        begin, end = H.indptr[last], H.indptr[last + 1]
        states, couplings = H.indices[begin:end], H.data[begin:end]
        keep = np.fromiter((s not in pooled for s in states.tolist()), dtype=bool,
                           count=states.size) & (couplings != 0)
        weights = imaginary_time_weights(diagonal[states[keep]], couplings[keep],
                                         anchor_energy, tau)
        for state, weight in zip(states[keep].tolist(), weights.tolist()):
            if state not in memory or -weight < memory[state]:
                memory[state] = -weight
                heapq.heappush(queue, (-weight, state))
        best = pop_best(queue, memory)
        if best is None:
            break
        last = best[1]
        pool.append(last)
        pooled.add(last)
        anchor_energy = min(anchor_energy, float(diagonal[last]))
    return np.array(pool)


def bark_fidelities(H, initial_state, ground_state, budgets, tau=DEFAULT_TAU) -> np.ndarray:
    """Fidelity of imaginary-time BARK with a budget of K bitstrings, for every K in budgets."""
    pool = bark_pool(H, initial_state, int(budgets[-1]), tau)
    sizes = np.minimum(budgets, pool.size)
    fidelity = {k: subspace_fidelity(H, pool[:k], ground_state) for k in np.unique(sizes)}
    return np.array([fidelity[k] for k in sizes])


# --------------------------------------------------------------------------- #
# SKQD
# --------------------------------------------------------------------------- #

class SKQD:
    """
    Sample-based Krylov quantum diagonalization, simulated exactly: the shots
    of step k are drawn from |<x| U(t)^k |b_0>|^2, U(t) = exp(-iHt), and every
    new bitstring is added to the pool. Every run draws its shots from a
    generator seeded with its own seed.
    """

    def __init__(self, H, eigenvalues: np.ndarray, eigenvectors: np.ndarray):
        self.H = H
        self.dimension = H.shape[0]
        self.eigenvalues = eigenvalues
        self.eigenvectors = eigenvectors
        self._eigenvectors_h = eigenvectors.conj().T
        # A run that has pooled every state reachable from b_0 cannot grow further.
        _, self._component = connected_components(abs(H), directed=False)
        self._component_size = np.bincount(self._component)

    def _trajectory(self, initial_state: int, t: float):
        """Yield the shot distributions |U(t)^k |b_0>|^2 for k = 1, 2, ..."""
        coefficients = self._eigenvectors_h[:, initial_state]
        first = 1
        while True:
            steps = np.arange(first, first + TRAJECTORY_BLOCK, dtype=float)
            amplitudes = self.eigenvectors @ (
                coefficients[:, None] * np.exp(-1j * np.outer(self.eigenvalues, steps * t)))
            probabilities = amplitudes.real ** 2 + amplitudes.imag ** 2
            for column in range(TRAJECTORY_BLOCK):
                yield probabilities[:, column]
            first += TRAJECTORY_BLOCK

    def _draw(self, probabilities: np.ndarray, n_shots: int, rng):
        cumulative = np.cumsum(probabilities)
        total = cumulative[-1]
        if not total > 0.0:
            return None
        draws = rng.random(n_shots) * total
        return np.minimum(np.searchsorted(cumulative, draws, side="right"), self.dimension - 1)

    def run(self, initial_state: int, t: float, n_shots: int, ground_state: np.ndarray,
            budgets: np.ndarray, seed, max_iterations: int = SKQD_MAX_ITERATIONS):
        """
        One SKQD run up to a pool of budgets[-1] bitstrings, shots drawn with
        np.random.default_rng(seed). Returns the pool sizes worth reading at
        budgets (see fidelity_at_budget) and the fidelities there.
        """
        initial_state, n_shots = int(initial_state), int(n_shots)
        rng = np.random.default_rng(seed)
        pool = np.array([initial_state])
        pooled = np.zeros(self.dimension, dtype=bool)
        pooled[initial_state] = True
        sector_size = self._component_size[self._component[initial_state]]
        trajectory = self._trajectory(initial_state, t)
        # Ground-state weight outside the pool, a lower bound on the infidelity:
        # only once it is tiny is it worth testing whether the run is exact.
        uncovered = np.abs(ground_state) ** 2
        uncovered[initial_state] = 0.0
        next_check = CONVERGED_INFIDELITY
        pool_sizes = []
        for _ in range(max_iterations):
            if pool.size >= budgets[-1] or pool.size >= sector_size:
                break
            shots = self._draw(next(trajectory), n_shots, rng)
            if shots is None:
                break
            fresh = np.unique(shots)
            fresh = fresh[~pooled[fresh]]
            if fresh.size == 0:
                continue
            pooled[fresh] = True
            pool = np.concatenate((pool, fresh))
            pool_sizes.append(pool.size)
            uncovered[fresh] = 0.0
            uncovered_mass = uncovered.sum()
            if uncovered_mass <= next_check:
                if 1.0 - subspace_fidelity(self.H, pool, ground_state) <= CONVERGED_INFIDELITY:
                    break
                next_check = uncovered_mass / 10.0

        sizes = np.array(pool_sizes)
        if sizes.size == 0:
            return sizes, np.empty(0)
        reached = np.searchsorted(sizes, budgets, side="right")
        wanted = np.unique(np.append(sizes[reached[reached > 0] - 1], sizes[-1]))
        return wanted, np.array([subspace_fidelity(self.H, pool[:k], ground_state)
                                 for k in wanted])

    def optimize(self, initial_state, ground_state, budgets, seed, n_repeats=3,
                 t_values=SKQD_T_VALUES, shot_values=SKQD_SHOT_VALUES) -> tuple:
        """
        The (t, n_shots) of lowest mean infidelity over budgets and n_repeats
        runs: a grid scan, refined by a parabola through the grid optimum and
        its neighbours along each axis, kept only where it does better. Repeat
        r of grid point k is seeded with (*seed, k, r), of the refined point
        with (*seed, len(grid), r). Scores within TIE_TOLERANCE are equal: the
        first in grid order wins, and the refined point must beat it by more.
        The refined t is rounded to REFINED_T_DIGITS significant digits.
        """
        grid = [(t, n) for t in t_values for n in shot_values]
        cache = {}

        def objective(t, n_shots, slot):
            key = (float(t), int(n_shots))
            if key not in cache:
                cache[key] = float(np.mean([
                    1.0 - fidelity_at_budget(*self.run(initial_state, *key, ground_state,
                                                       budgets, (*seed, slot, repeat)), budgets)
                    for repeat in range(n_repeats)]))
            return cache[key]

        scores = {key: objective(*key, slot) for slot, key in enumerate(grid)}
        lowest = min(scores.values())
        best_t, best_shots = next(key for key in grid
                                  if scores[key] - lowest <= TIE_TOLERANCE * abs(lowest))
        best_score = scores[(best_t, best_shots)]
        refined_t = parabolic_minimum(t_values, best_t, lambda x: scores[(x, best_shots)])
        refined_t = float(f"{refined_t:.{REFINED_T_DIGITS}g}")
        refined_shots = parabolic_minimum(shot_values, best_shots,
                                          lambda x: scores[(best_t, x)])
        refined_shots = max(1, int(round(refined_shots)))
        if (refined_t, refined_shots) != (best_t, best_shots):
            refined = objective(refined_t, refined_shots, len(grid))
            if refined < best_score - TIE_TOLERANCE * abs(best_score):
                best_t, best_shots = float(refined_t), refined_shots
        return float(best_t), int(best_shots)


def parabolic_minimum(values: tuple, best, evaluate) -> float:
    """Vertex of the parabola through the grid point best and its two neighbours."""
    values = list(values)
    position = values.index(best)
    if position == 0 or position == len(values) - 1:
        return float(best)
    x0, x1, x2 = (float(v) for v in values[position - 1:position + 2])
    y0, y1, y2 = (evaluate(v) for v in values[position - 1:position + 2])
    denominator = (x0 - x1) * (x0 - x2) * (x1 - x2)
    if denominator == 0.0:
        return x1
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denominator
    b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denominator
    if a <= 0.0:
        return x1
    return float(np.clip(-b / (2.0 * a), x0, x2))
