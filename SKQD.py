"""
Author: Emil Rosanowski
This will be the implementation of the SKQD protocol.
As this is only a simulation, we will simulate the quantum part.

We will start with an initial state (given as an index in the basis).
For a given time parameter t, we will precompute U(t)=e^{-iHt}.
Then, U(t) will be applied to the current state, resulting in a new state.
Then we will draw n_shots samples according to the probability distribution of the new state.
This is one iteration and at the end of the iteration, we will add the sampled states to the pool.
In every iteration, the Hamiltonian is projected onto the pool and diagonalized to find the ground state of the projected Hamiltonian.
"""

import numpy as np
from scipy.linalg import expm
from scipy.sparse import issparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import expm as sparse_expm, expm_multiply

from Subspace import (TIE_TOLERANCE, GrowingProjection, lowest_eigenpair,
                      lowest_eigenspace_fidelity)

# Significant digits of the t that optimize_general extrapolates between grid
# points, so that it is the same number on every machine.
REFINED_T_DIGITS = 3

# Why a run stopped, stored in ``SKQD.termination`` after every run.
#
# The first three are exact: past them, no further sample can change what the
# run reports. Only the last is a choice, and it is the safety net that keeps a
# single run from blocking a whole study. It is needed: a run whose ground state
# sits on bitstrings the time evolution reaches with a probability of 1e-20 per
# shot -- the Neel states at large anisotropy -- keeps finding a new state every
# few hundred iterations and would otherwise never end.
#
# What it replaces is a patience of six iterations without a new state. That
# counted iterations rather than evolution time, so at small t -- which the
# parameter scan favours -- it stopped after a fraction of a time unit, short of
# the sector, and the curve showed a plateau no SKQD run actually has.
BUDGET = "budget"                   # the pool reached the caller's budget
SECTOR = "sector"                   # every state reachable from the initial state is pooled
CONVERGED = "converged"             # the projected ground state is the true one to round-off
MAX_ITERATIONS = "max_iterations"   # safety cap on the applications of U(t) was hit

# Cap on the applications of U(t) in one run, i.e. on the Krylov dimension.
# Runs that converge need a few hundred; see ``full_skqd_run``.
DEFAULT_MAX_ITERATIONS = 10_000

# Infidelity below which a run counts as converged and stops. Close to the
# round-off of the fidelity itself, so stopping there loses nothing a plot shows.
CONVERGED_INFIDELITY = 1e-14

# The states of this many consecutive iterations are computed in one matrix
# product when the eigendecomposition is known, see ``_trajectory``.
TRAJECTORY_BLOCK = 64

# ``expm_multiply`` recomputes the whole Al-Mohy & Higham setup on every call:
# the trace, the shifted operator, the exact 1-norm and -- because ||tH||_1 is
# far above the cheap-path cutoff of condition (3.13) for these Hamiltonians --
# a ``onenormest`` of A^p for p up to 8, which is a few hundred extra sparse
# mat-vecs. All of it depends only on (H, t), which is fixed for an entire run,
# so it is computed once per t and cached. The private imports are guarded; if a
# future scipy renames them we fall back to the public entry point.
try:
    from scipy.sparse.linalg._expm_multiply import (
        LazyOperatorNormInfo,
        _exact_1_norm,
        _expm_multiply_simple_core,
        _fragment_3_1,
        _ident_like,
        _trace,
    )
    _EXPM_PLAN_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the installed scipy
    _EXPM_PLAN_AVAILABLE = False

_EXPM_TOL = 2.0 ** -53


def fidelity_at_budget(pool_sizes: np.ndarray, fidelities: np.ndarray, budgets) -> np.ndarray:
    """
    Fidelity recorded at the last pool size that does not exceed ``budgets``.

    A full run records its fidelity at the pool sizes it happens to pass through
    -- one per added state for BARK, a random jump per iteration for SKQD -- so
    the curves of two protocols are sampled on different grids and cannot be
    averaged point by point. Reading each run as the step function "what did this
    protocol deliver with a budget of K unique bitstrings" puts every run on a
    common grid, which is what makes an average over Hamiltonians well defined.

    ``budgets`` may be a scalar or an array. Budgets below the first recorded
    pool size give 0, and budgets beyond the last one give the final fidelity:
    a protocol that has terminated cannot improve, so carrying its last value
    forward is the honest reading rather than a gap in the average.
    """
    pool_sizes = np.asarray(pool_sizes)
    fidelities = np.asarray(fidelities)
    if pool_sizes.size == 0:
        return np.zeros_like(np.asarray(budgets, dtype=float))
    reached = np.searchsorted(pool_sizes, budgets, side="right")
    return np.where(reached > 0, fidelities[np.maximum(reached - 1, 0)], 0.0)


class SKQD:
    def __init__(self, hamiltonian: np.ndarray,
                 eigenvalues: np.ndarray | None = None,
                 eigenvectors: np.ndarray | None = None):
        """
        Initialize the SKQD protocol with a given Hamiltonian and initial state.

        The Hamiltonian may be dense or any scipy sparse matrix. If the caller
        already has the eigendecomposition H = V diag(E) V^dagger, passing
        ``eigenvalues`` and ``eigenvectors`` lets U(t) be applied from it
        directly instead of going through a matrix exponential. For any Hilbert
        space small enough to diagonalize densely -- which at these system sizes
        means everything up to about 4096 states -- that is by far the cheapest
        route, and the caller is expected to supply it.
        """
        self.projection = GrowingProjection(hamiltonian)
        self.hamiltonian = hamiltonian
        self.dimension = self.projection.dimension
        self.is_sparse = issparse(hamiltonian)
        self._csr = self.projection.matrix
        self.eigenvalues = None if eigenvalues is None else np.asarray(eigenvalues)
        self.eigenvectors = None if eigenvectors is None else np.asarray(eigenvectors)
        self._eigenvectors_h = None if self.eigenvectors is None else self.eigenvectors.conj().T
        self._unitary_cache = {}
        self._phase_cache = {}
        self._generator_cache = {}
        self._expm_plan_cache = {}

        # Connected components of the graph of H: the bitstrings any time
        # evolution from a given initial state can ever reach. A run that has
        # pooled its whole component can stop, exactly as BARK stops when its
        # frontier is empty. Every member is reachable in practice too -- for the
        # Heisenberg family every one has non-zero time-averaged probability --
        # but some only at 1e-20 per shot, which is what MAX_ITERATIONS is for.
        _, self._component = connected_components(self._csr, directed=False)
        self._component_size = np.bincount(self._component)

        # Why the last run stopped and after how many applications of U(t).
        self.termination = None
        self.iterations = 0

    def sector_size(self, initial_state_index: int) -> int:
        """Number of bitstrings reachable from ``initial_state_index``, itself included."""
        return int(self._component_size[self._component[int(initial_state_index)]])

    # ------------------------------------------------------------------ #
    # Time evolution
    # ------------------------------------------------------------------ #

    def compute_unitary(self, t: float) -> np.ndarray:
        """
        Compute the unitary evolution operator U(t) = exp(-i * H * t).

        If the eigendecomposition was supplied, U(t) = V exp(-i E t) V^dagger is
        assembled from it, which is far cheaper than a matrix exponential and
        exact to machine precision. Otherwise ``expm`` is used, as before.
        Results are cached per t, since a run reuses the same t throughout.
        """
        key = float(t)
        if key not in self._unitary_cache:
            if self.eigenvalues is not None and self.eigenvectors is not None:
                phases = np.exp(-1j * self.eigenvalues * key)
                unitary = (self.eigenvectors * phases) @ self.eigenvectors.conj().T
            elif self.is_sparse:
                # sparse_expm works in CSC; note the result is dense in content, so
                # for large systems supplying the eigendecomposition is the only
                # affordable route.
                unitary = sparse_expm(-1j * self._csr.tocsc() * key)
            else:
                unitary = expm(-1j * self.hamiltonian * key)
            self._unitary_cache[key] = unitary
        return self._unitary_cache[key]

    def apply_unitary(self, state: np.ndarray, unitary: np.ndarray) -> np.ndarray:
        """
        Apply the unitary evolution operator U(t) to the given state.
        """
        return unitary @ state

    def _expm_plan(self, t: float):
        """
        The scaling-and-squaring parameters of ``expm_multiply`` for a fixed t.

        Returns ``(shifted_generator, mu, m_star, s)``, everything the Taylor
        core needs, so that repeated evolutions at the same t skip the trace,
        the 1-norm and the norm estimates of the operator powers entirely.
        """
        key = float(t)
        plan = self._expm_plan_cache.get(key)
        if plan is not None:
            return plan

        generator = (-1j * key) * self._csr
        mu = _trace(generator) / float(self.dimension)
        shifted = generator - mu * _ident_like(generator)
        one_norm = _exact_1_norm(shifted)
        if one_norm == 0:
            m_star, s = 0, 1
        else:
            norm_info = LazyOperatorNormInfo(shifted, A_1_norm=one_norm, ell=2)
            m_star, s = _fragment_3_1(norm_info, 1, _EXPM_TOL, ell=2)

        plan = (shifted, mu, m_star, s)
        self._expm_plan_cache[key] = plan
        return plan

    def evolve(self, state: np.ndarray, t: float) -> np.ndarray:
        """
        Return U(t) @ state, avoiding the construction of U(t) where possible.

        Mathematically identical to ``apply_unitary(state, compute_unitary(t))``,
        only cheaper. Three routes:

        * eigendecomposition supplied: apply the phases in the eigenbasis, which
          costs two matrix-vector products instead of assembling U;
        * sparse Hamiltonian: Krylov ``expm_multiply``, which never forms U at
          all -- ``sparse_expm`` would return a matrix that is dense in content,
          so it is both slow and no cheaper in memory. The per-t setup is cached
          (see ``_expm_plan``), leaving only the Taylor mat-vecs per call;
        * dense Hamiltonian: the cached ``expm``, as before.
        """
        key = float(t)

        if self.eigenvalues is not None and self.eigenvectors is not None:
            if key not in self._phase_cache:
                self._phase_cache[key] = np.exp(-1j * self.eigenvalues * key)
            return self.eigenvectors @ (self._phase_cache[key] * (self._eigenvectors_h @ state))

        if self.is_sparse:
            if _EXPM_PLAN_AVAILABLE:
                shifted, mu, m_star, s = self._expm_plan(key)
                return _expm_multiply_simple_core(shifted, state, 1.0, mu, m_star, s,
                                                  _EXPM_TOL)
            if key not in self._generator_cache:
                self._generator_cache[key] = (-1j * key) * self._csr
            return expm_multiply(self._generator_cache[key], state)

        return self.apply_unitary(state, self.compute_unitary(key))

    def _trajectory(self, initial_state_index: int, t: float):
        """
        Yield the shot distributions |U(t)^k |b_0>|^2 for k = 1, 2, ...

        The same distributions as evolving a state vector step by step, but with
        the eigendecomposition the k-th state is V exp(-i E k t) V^dagger |b_0>
        directly, so ``TRAJECTORY_BLOCK`` consecutive steps are one matrix-matrix
        product instead of twice as many matrix-vector products -- about fifty
        times cheaper per step at N = 12, which is what makes a generous
        ``max_iterations`` affordable. Computing each phase from k rather than
        multiplying them up also keeps the phases free of accumulated round-off.
        Without the eigendecomposition the state is evolved step by step.
        """
        initial_state_index = int(initial_state_index)

        if self.eigenvalues is not None and self.eigenvectors is not None:
            coefficients = self._eigenvectors_h[:, initial_state_index]
            first = 1
            while True:
                steps = np.arange(first, first + TRAJECTORY_BLOCK, dtype=float)
                amplitudes = self.eigenvectors @ (
                    coefficients[:, None] * np.exp(-1j * np.outer(self.eigenvalues, steps * t)))
                probabilities = amplitudes.real ** 2 + amplitudes.imag ** 2
                for column in range(TRAJECTORY_BLOCK):
                    yield probabilities[:, column]
                first += TRAJECTORY_BLOCK

        state = np.zeros(self.dimension, dtype=complex)
        state[initial_state_index] = 1.0
        while True:
            state = np.asarray(self.evolve(state, t)).ravel()
            yield np.abs(state) ** 2

    def _draw(self, probabilities: np.ndarray, n_shots: int, rng=np.random):
        """
        ``n_shots`` basis states drawn from ``probabilities``, or None if it is zero.

        Sampling straight from the cumulative distribution skips the validation
        and the internal copies of np.random.choice. ``rng`` is a
        ``np.random.Generator``, or the global stream by default.
        """
        cumulative = np.cumsum(probabilities)
        total = cumulative[-1]
        if not (total > 0.0):
            return None
        draws = rng.random(n_shots) * total
        return np.minimum(np.searchsorted(cumulative, draws, side="right"),
                          self.dimension - 1)

    def project_hamiltonian(self, pool) -> np.ndarray:
        """
        Project the Hamiltonian onto the subspace spanned by the states in the pool.

        Only used by external callers now; the protocol itself grows the block
        incrementally through ``self.projection``.
        """
        pool = np.asarray(pool, dtype=np.int64)
        return self._csr[pool][:, pool].toarray()

    # ------------------------------------------------------------------ #
    # Running
    # ------------------------------------------------------------------ #

    def sweep(self, initial_state_index: int, t: float, n_shots: int,
              correct_state: np.ndarray, target_fidelities,
              correct_probabilities: np.ndarray | None = None,
              max_iterations: int = DEFAULT_MAX_ITERATIONS) -> np.ndarray:
        """
        Pool size at which each of ``target_fidelities`` is first reached.

        The sampled trajectory does not depend on the target fidelity: the
        diagonalization is only read to test the stopping condition and never
        feeds back into the pool, so one trajectory answers every target at
        once. Targets are checked in ascending order and each is recorded at the
        first iteration whose fidelity clears it, which is exactly what running
        the protocol separately per target used to produce.

        Returns one pool size per entry of ``target_fidelities``, in the order
        given, with ``np.inf`` for any target not reached before the run stopped:
        with its whole sector pooled, or after ``max_iterations`` applications of
        U(t). ``self.termination`` says which.
        """
        targets = np.atleast_1d(np.asarray(target_fidelities, dtype=float))
        order = np.argsort(targets, kind="stable")
        sorted_targets = targets[order]
        sorted_results = np.full(sorted_targets.size, np.inf)
        if sorted_targets.size == 0:
            return sorted_results

        if correct_probabilities is None:
            correct_probabilities = np.abs(correct_state) ** 2

        initial_state_index = int(initial_state_index)
        n_shots = int(n_shots)

        projection = self.projection
        projection.reset()
        projection.extend([initial_state_index])
        sector_size = self.sector_size(initial_state_index)
        trajectory = self._trajectory(initial_state_index, t)

        # Probability mass of the true ground state that the pool already covers.
        # For *any* unit vector v supported on the pool, |<g|v>|^2 is bounded by
        # this mass (it is the squared norm of the projection of the ground state
        # onto the pool). So when the mass is below the lowest target still open,
        # no eigenvector of the projected block can clear it and the whole
        # diagonalization can be skipped -- an exact shortcut, not a heuristic,
        # and the one that removes most of the cost: with a dense ground state,
        # a high target needs a pool spanning nearly the whole Hilbert space, and
        # every iteration before that used to pay a full O(k^3) solve to learn
        # what this bound settles in O(shots).
        covered_mass = float(correct_probabilities[initial_state_index])

        next_target = 0
        self.termination = None
        self.iterations = 0
        while next_target < sorted_targets.size:
            # Same stopping rules as ``full_skqd_run``.
            if projection.size >= sector_size:
                self.termination = SECTOR
                break   # nothing left to sample; every remaining target is unreachable
            if self.iterations >= max_iterations:
                self.termination = MAX_ITERATIONS
                break

            # Sample n_shots states according to the probability distribution of
            # the next evolved state.
            self.iterations += 1
            sampled_indices = self._draw(next(trajectory), n_shots)
            if sampled_indices is None:
                break

            # Add the sampled states to the pool which are not already in the pool
            fresh = projection.extend(sampled_indices)
            if fresh.size == 0:
                continue    # nothing new, the fidelity cannot have changed

            covered_mass += float(correct_probabilities[fresh].sum())
            # The slack absorbs the rounding drift of the running sum, so the
            # bound can never skip a diagonalization that would have cleared the
            # target by a hair.
            if covered_mass + 1e-12 < sorted_targets[next_target]:
                continue

            # Fidelity of the lowest eigenspace of the projected Hamiltonian.
            # Only the pooled entries of the ground state enter.
            fidelity = lowest_eigenspace_fidelity(projection.block,
                                                  correct_state[projection.pool])

            while (next_target < sorted_targets.size
                   and fidelity >= sorted_targets[next_target]):
                sorted_results[next_target] = projection.size
                next_target += 1

        results = np.empty_like(sorted_results)
        results[order] = sorted_results
        return results

    def test_run(self, initial_state_index: int, t: float, n_shots: int,
                 correct_state: np.ndarray, target_fidelity: float):
        """
        Run the SKQD protocol until the target fidelity is reached.

        Returns the pool size at that point, or ``np.inf`` if the pool stopped
        growing first.
        """
        pool_size = self.sweep(initial_state_index, t, n_shots, correct_state,
                               [target_fidelity])[0]
        return pool_size if not np.isfinite(pool_size) else int(pool_size)
    
    def full_skqd_run(self, initial_state_index: int, t: float, n_shots: int,
              correct_state: np.ndarray,
              max_pool_size: int | None = None,
              budgets: np.ndarray | None = None,
              max_iterations: int = DEFAULT_MAX_ITERATIONS,
              seed=None) -> tuple[np.ndarray, np.ndarray]:
        """
        Run SKQD until it cannot improve any more, recording the whole trajectory.

        Returns ``(pool_sizes, fidelities)``, one entry per iteration that added
        at least one state. Why the run stopped is left in ``self.termination``
        and the number of applications of U(t) in ``self.iterations``:

        * ``BUDGET``: the pool reached ``max_pool_size``;
        * ``SECTOR``: every bitstring reachable from the initial state is pooled,
          so no shot can ever add another -- BARK's own stopping point;
        * ``CONVERGED``: the infidelity is at most ``CONVERGED_INFIDELITY``;
        * ``MAX_ITERATIONS``: the safety cap. Only this one cuts a run short of
          what more shots could still give, so it is the one to report.

        None of them looks at whether the last few iterations found anything,
        which is what lets a run at small t keep going for as long as it needs.

        ``max_pool_size`` stops the run once the pool has reached that many
        unique bitstrings, which is what keeps a full run affordable at larger
        system sizes. The last iteration may overshoot the budget -- it draws
        ``n_shots`` shots at once and cannot know which of them are new -- so the
        budget is not enforced exactly here. ``fidelity_at_budget`` resolves that
        by reading the last pool size at or below the budget, which is also the
        right accounting: a protocol that jumps from 400 to 900 states really
        does have only 400 of them when it is given 500.

        ``budgets`` restricts the diagonalizations to the ones a caller that only
        wants to read the curve at those budgets actually needs, plus the final
        pool. The sampling loop then runs without diagonalizing at all and the
        fidelities are recovered afterwards from ``prefix_block``. The numbers
        are *identical*, not approximated -- and this is the difference between a
        cheap and an unaffordable study, since a run to pool size K would
        otherwise pay K / n_shots growing solves and the parameter scan repeats
        that for every point of its grid.

        ``seed`` (an int or a sequence of ints) gives the run a random generator
        of its own; without it the shots come from the global stream. With the
        global stream, a run that stops a step earlier or later -- which the
        convergence test above can decide on round-off -- shifts the shots of
        every run after it, so their results become machine-dependent too.
        """
        initial_state_index = int(initial_state_index)
        n_shots = int(n_shots)
        max_iterations = int(max_iterations)
        rng = np.random if seed is None else np.random.default_rng(seed)

        projection = self.projection
        projection.reset()
        projection.extend([initial_state_index])
        sector_size = self.sector_size(initial_state_index)
        trajectory = self._trajectory(initial_state_index, t)

        # Ground-state probability outside the pool, kept per state and summed
        # afresh rather than as a running total, so that it can be compared with
        # values far below the round-off of a sum of order one. The infidelity
        # can never be smaller than it (see ``sweep``), so the convergence test
        # only diagonalizes once it has fallen to CONVERGED_INFIDELITY, and after
        # a failed test only once it has fallen another decade.
        uncovered = np.abs(correct_state) ** 2
        uncovered[initial_state_index] = 0.0
        next_check = CONVERGED_INFIDELITY

        pool_sizes = []
        fidelities = []
        self.termination = None
        self.iterations = 0

        while True:
            if max_pool_size is not None and projection.size >= max_pool_size:
                self.termination = BUDGET
                break
            if projection.size >= sector_size:
                self.termination = SECTOR
                break
            if self.iterations >= max_iterations:
                self.termination = MAX_ITERATIONS
                break

            # Sample n_shots states according to the probability distribution of
            # the next evolved state.
            self.iterations += 1
            sampled_indices = self._draw(next(trajectory), n_shots, rng)
            if sampled_indices is None:
                break

            # Add the sampled states to the pool which are not already in the pool
            fresh = projection.extend(sampled_indices)
            if fresh.size == 0:
                continue    # nothing new to record, keep evolving

            pool_sizes.append(projection.size)
            uncovered[fresh] = 0.0

            if budgets is None:
                # Fidelity of the lowest eigenspace of the projected Hamiltonian.
                # Only the pooled entries of the ground state enter.
                fidelity = lowest_eigenspace_fidelity(projection.block,
                                                      correct_state[projection.pool])
                fidelities.append(fidelity)
                if 1.0 - fidelity <= CONVERGED_INFIDELITY:
                    self.termination = CONVERGED
                    break
                continue

            # Otherwise diagonalized below, only where it is needed -- apart from
            # the rare convergence test.
            uncovered_mass = uncovered.sum()
            if uncovered_mass <= next_check:
                fidelity = lowest_eigenspace_fidelity(projection.block,
                                                      correct_state[projection.pool])
                if 1.0 - fidelity <= CONVERGED_INFIDELITY:
                    self.termination = CONVERGED
                    break
                next_check = uncovered_mass / 10.0

        if budgets is None:
            return np.array(pool_sizes), np.array(fidelities)

        sizes = np.array(pool_sizes)
        if sizes.size == 0:
            return sizes, np.empty(0)

        # The pool sizes worth a solve: for every budget the last one that does
        # not exceed it -- which is what ``fidelity_at_budget`` will read -- plus
        # the final pool, so the caller can still see where the run ended.
        reached = np.searchsorted(sizes, budgets, side="right")
        wanted = np.unique(np.append(sizes[reached[reached > 0] - 1], sizes[-1]))

        for size in wanted:
            size = int(size)
            fidelities.append(lowest_eigenspace_fidelity(projection.prefix_block(size),
                                                         correct_state[projection.pool[:size]]))

        return wanted, np.array(fidelities)

    # ------------------------------------------------------------------ #
    # Parameter search
    # ------------------------------------------------------------------ #

    @staticmethod
    def _parabolic_minimum(values: tuple, best, evaluate) -> float:
        """
        Vertex of the parabola through the best grid point and its two neighbours.

        Returns the grid point itself when it sits on the edge of the grid or when
        the three points are not convex, i.e. when there is no interior minimum to
        extrapolate to.
        """
        values = list(values)
        position = values.index(best)
        if position == 0 or position == len(values) - 1:
            return float(best)

        x0, x1, x2 = (float(values[position - 1]), float(values[position]),
                      float(values[position + 1]))
        y0, y1, y2 = (evaluate(values[position - 1]), evaluate(values[position]),
                      evaluate(values[position + 1]))

        denominator = (x0 - x1) * (x0 - x2) * (x1 - x2)
        if denominator == 0.0:
            return x1
        a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denominator
        b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denominator
        if a <= 0.0:
            return x1  # concave or flat: no interior minimum
        return float(np.clip(-b / (2.0 * a), x0, x2))
    
    @staticmethod
    def _parabolic_maximum(values: tuple, best, evaluate) -> float:
        """
        Vertex of the parabola through the best grid point and its two neighbours.

        Returns the grid point itself when it sits on the edge of the grid or when
        the three points are not convex, i.e. when there is no interior maximum to
        extrapolate to.
        """
        values = list(values)
        position = values.index(best)
        if position == 0 or position == len(values) - 1:
            return float(best)

        x0, x1, x2 = (float(values[position - 1]), float(values[position]),
                      float(values[position + 1]))
        y0, y1, y2 = (evaluate(values[position - 1]), evaluate(values[position]),
                      evaluate(values[position + 1]))

        denominator = (x0 - x1) * (x0 - x2) * (x1 - x2)
        if denominator == 0.0:
            return x1
        a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denominator
        b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denominator
        if a >= 0.0:
            return x1  # concave or flat: no interior maximum
        return float(np.clip(-b / (2.0 * a), x0, x2))

    def optimize_many(self, initial_state_index: int, correct_state: np.ndarray,
                      target_fidelities,
                      t_values: tuple = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0),
                      shot_values: tuple = (10, 25, 50, 100),
                      n_repeats: int = 3,
                      correct_probabilities: np.ndarray | None = None,
                      max_iterations: int = DEFAULT_MAX_ITERATIONS) -> list:
        """
        Optimize (t, n_shots) for every target fidelity in one grid scan.

        The pool size is a noisy, piecewise-constant function of (t, n_shots), which
        gives a simplex method no descent direction to follow. Instead we always scan
        the full fixed 6 x 4 grid, then extrapolate to a refined optimum by fitting a
        parabola through the best grid point and its neighbours along each axis. The
        extrapolated point is evaluated and only kept if it actually beats the grid.

        Because one sampled trajectory yields the pool size for every target at
        once (see ``sweep``), the grid is scanned once instead of once per target
        -- previously a five-fidelity study paid for five identical 72-run scans
        per initial state. The per-fidelity choice of (t, n_shots) is unaffected.

        Note that the fidelities now share their trajectories rather than each
        getting an independent draw. The estimator is unchanged in distribution;
        the fidelity columns of a row are now paired instead of independent.

        Returns one ``(best_t, best_n_shots, best_pool_size)`` triple per entry of
        ``target_fidelities``, in the order given.
        """
        targets = np.atleast_1d(np.asarray(target_fidelities, dtype=float))
        if correct_probabilities is None:
            correct_probabilities = np.abs(correct_state) ** 2

        # A failed run must score strictly worse than the worst possible success,
        # which is a pool spanning the whole Hilbert space.
        penalty = float(self.dimension + 1)

        cache = {}

        def objective(t: float, n_shots: int) -> np.ndarray:
            """Mean pool size over the repeats, one entry per target fidelity."""
            key = (float(t), int(n_shots))
            if key not in cache:
                runs = np.stack([
                    self.sweep(initial_state_index, float(t), int(n_shots),
                               correct_state, targets,
                               correct_probabilities=correct_probabilities,
                               max_iterations=max_iterations)
                    for _ in range(n_repeats)
                ])
                runs = np.where(np.isfinite(runs), runs, penalty)
                cache[key] = runs.mean(axis=0)
            return cache[key]

        # Scan the full grid once, for all fidelities together.
        grid = {(t, n_shots): objective(t, n_shots)
                for t in t_values for n_shots in shot_values}

        results = []
        for position in range(targets.size):
            scores = {key: float(value[position]) for key, value in grid.items()}
            best_t, best_shots = min(scores, key=scores.get)
            best_pool_size = scores[(best_t, best_shots)]

            # Extrapolate along each axis through the grid optimum
            refined_t = self._parabolic_minimum(t_values, best_t,
                                                lambda x: scores[(x, best_shots)])
            refined_shots = self._parabolic_minimum(shot_values, best_shots,
                                                    lambda x: scores[(best_t, x)])
            refined_shots = max(1, int(round(refined_shots)))

            if (refined_t, refined_shots) != (best_t, best_shots):
                refined_pool_size = float(objective(refined_t, refined_shots)[position])
                if refined_pool_size < best_pool_size:
                    best_t, best_shots = float(refined_t), refined_shots
                    best_pool_size = refined_pool_size

            results.append((float(best_t), int(best_shots), best_pool_size))

        return results

    def optimize(self, initial_state_index: int, correct_state: np.ndarray,
                 target_fidelity: float,
                 t_values: tuple = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0),
                 shot_values: tuple = (10, 25, 50, 100),
                 n_repeats: int = 3,
                 max_iterations: int = DEFAULT_MAX_ITERATIONS):
        """
        Single-fidelity form of ``optimize_many``.

        Returns (best_t, best_n_shots, best_pool_size).
        """
        return self.optimize_many(initial_state_index, correct_state,
                                  [target_fidelity], t_values=t_values,
                                  shot_values=shot_values, n_repeats=n_repeats,
                                  max_iterations=max_iterations)[0]
    
    def optimize_general(self, initial_state_index: int, correct_state: np.ndarray,
                        max_pool_size: int,
                      t_values: tuple = (0.02, 0.05, 0.15, 0.5, 1.5, 4.0, 10.0),
                      shot_values: tuple = (10, 30, 100, 300, 1000),
                      n_repeats: int = 3,
                      budgets: np.ndarray | None = None,
                      max_iterations: int = DEFAULT_MAX_ITERATIONS,
                      seed=None) -> tuple:
        """
        Like ``optimize_many``, but for a fixed budget of unique bitstrings:
        minimize the mean infidelity along the whole trajectory, read at
        ``budgets`` (all at most ``max_pool_size``). One pair (t, n_shots) is
        chosen for the whole curve, not one per budget. Without ``budgets`` only
        ``max_pool_size`` itself is read, i.e. the fidelity at the largest budget
        is maximized, as before.

        The infidelity is averaged linearly, not in its logarithm: once a run has
        covered the whole symmetry sector its infidelity drops to round-off, and
        in the logarithm those few budgets would outweigh all the others.

        The budget is what has to be held fixed, not the number of applications
        of U(t). A run of ``n_applications`` iterations consumes roughly
        ``n_applications * n_shots`` shots, so optimizing at a fixed iteration
        count lets ``n_shots`` buy extra resources: more shots is strictly more
        coverage, the optimum pins to the largest entry of ``shot_values``, and
        the winner has spent several times what the loser did. At a fixed budget
        the same knob is a real trade-off instead -- few wide iterations sampling
        a strongly correlated early distribution, against many narrow ones -- and
        overshooting the budget in one coarse jump is paid for rather than free.

        With ``seed`` (a sequence of ints), repeat r of the k-th grid point
        draws its shots from a generator seeded with ``(*seed, k, r)``, and of
        the extrapolated point with ``(*seed, len(grid), r)``, so no run can
        shift the shots of another. Scores within TIE_TOLERANCE of each other
        count as equal: the first of them in grid order wins, and the
        extrapolated point has to be better by more than that. The
        extrapolated t is rounded to REFINED_T_DIGITS significant digits: the
        parabola amplifies the round-off of the scores, to about 1e-12 in t,
        and a t that differs in its last digits shifts the shot distributions
        enough to flip a draw now and then.

        Returns ``(best_t, best_n_shots)``.
        """
        if budgets is None:
            budgets = [max_pool_size]
        grid = [(t, n_shots) for t in t_values for n_shots in shot_values]
        cache = {}

        def objective(t: float, n_shots: int, slot: int) -> float:
            """Mean infidelity over the budgets and the repeats."""
            key = (float(t), int(n_shots))
            if key not in cache:
                # ``budgets`` leaves one diagonalization per budget instead of one
                # per iteration, which is what makes scanning the grid cheap.
                cache[key] = float(np.mean([
                    1.0 - fidelity_at_budget(*self.full_skqd_run(
                        initial_state_index, float(t), int(n_shots), correct_state,
                        max_pool_size=max_pool_size, budgets=budgets,
                        max_iterations=max_iterations,
                        seed=None if seed is None else [*seed, slot, repeat]),
                        budgets)
                    for repeat in range(n_repeats)
                ]))
            return cache[key]

        # Scan the full grid once.
        scores = {key: objective(*key, slot) for slot, key in enumerate(grid)}

        lowest = min(scores.values())
        best_t, best_shots = next(key for key in grid
                                  if scores[key] - lowest <= TIE_TOLERANCE * abs(lowest))
        best_infidelity = scores[(best_t, best_shots)]

        # Extrapolate along each axis through the grid optimum
        refined_t = self._parabolic_minimum(t_values, best_t,
                                            lambda x: scores[(x, best_shots)])
        refined_t = float(f"{refined_t:.{REFINED_T_DIGITS}g}")
        refined_shots = self._parabolic_minimum(shot_values, best_shots,
                                                lambda x: scores[(best_t, x)])
        refined_shots = max(1, int(round(refined_shots)))

        # Only keep the extrapolated point if it actually beats the grid.
        if (refined_t, refined_shots) != (best_t, best_shots):
            refined = objective(refined_t, refined_shots, len(grid))
            if refined < best_infidelity - TIE_TOLERANCE * abs(best_infidelity):
                best_t, best_shots = float(refined_t), refined_shots

        return (float(best_t), int(best_shots))