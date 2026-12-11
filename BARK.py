'''
Author: Emil Rosanowski
This will be a simple implementation of the BARK protocol.
We will start with an initial state (given as an index in the basis), then the Hamiltonian will be applied once in each iteration.
After each application, we will have a set of basis states with non-zero amplitudes.
We will use Johann's methods to rate them according to their potential to lower the energy of the system.
This proxy will be stored as well as memory.
The state with the highest potential will be selected and added to the pool.
Then the next iteration will be performed. If the potential of another state in the memory is higher, it will be selected instead of the new state.
Every n times, a full diagonalization of the projected Hamiltonian will be performed to check the current performance.
Note: for test purposes, we choose n=1, effectively tracking how well Johann's method performs at the same time.
'''

import heapq

import numpy as np
from scipy.sparse.linalg import lobpcg

from Subspace import (TIE_TOLERANCE, GrowingProjection, lowest_eigenpair,
                      lowest_eigenspace_fidelity)


def pop_best(queue: list, memory: dict):
    """
    Remove the best candidate from ``memory`` and return it as ``(key, state)``.

    ``queue`` is a heap of ``(key, state)``, lower key is better, whose entries
    are valid only while ``memory[state] == key``; outdated ones are dropped.
    Keys within TIE_TOLERANCE of the lowest one, relative to it, count as tied,
    and among them the smallest basis-state index wins -- see TIE_TOLERANCE for
    why exact float comparison would make the choice machine-dependent. Returns
    None once no valid entry is left.
    """
    tied = []
    while queue:
        key, state = heapq.heappop(queue)
        if memory.get(state) != key:
            continue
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


class BARK:
    def __init__(self, hamiltonian: np.ndarray, warm_start_threshold: int = 150,
                 warm_start_patience: int = 5, stochastic: bool = False):
        """
        Initialize the BARK protocol with a given Hamiltonian and initial state.

        The Hamiltonian may be a dense array or any scipy sparse matrix; a CSR
        copy is kept so rows can be read off cheaply and the projected block can
        be grown incrementally.

        ``warm_start_threshold`` is the pool size above which the projected
        Hamiltonian is diagonalized with a warm-started iterative solver instead
        of an exact ``eigh``. ``warm_start_patience`` is how many consecutive
        warm-start failures are tolerated before the route is abandoned for the
        rest of the run (see ``lowest_eigenpair``).
        """
        self.projection = GrowingProjection(hamiltonian)
        self.hamiltonian = hamiltonian
        self.dimension = self.projection.dimension
        self.warm_start_threshold = warm_start_threshold
        self.warm_start_patience = warm_start_patience
        self.stochastic = stochastic

        self._csr = self.projection.matrix
        # Read off once instead of per candidate: Johann's method needs H[s, s]
        # for every candidate s, and pulling it out of CSR row by row was one
        # sparse lookup per candidate per iteration.
        self._diagonal = np.real(self._csr.diagonal())

        self._warm_start_enabled = True
        self._warm_start_failures = 0
        self.warm_starts_attempted = 0
        self.warm_starts_accepted = 0

    # ------------------------------------------------------------------ #
    # Ranking
    # ------------------------------------------------------------------ #

    def apply_hamiltonian(self, index: int) -> np.ndarray:
        """
        Apply the Hamiltonian to the state corresponding to the given index.
        Return the basis states with non-zero amplitude.
        """
        begin, end = self._csr.indptr[int(index)], self._csr.indptr[int(index) + 1]
        return self._csr.indices[begin:end]

    def apply_hamiltonian_with_amplitudes(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Apply the Hamiltonian to the state corresponding to the given index.
        Return the basis states with non-zero amplitude and their amplitudes.
        """
        begin, end = self._csr.indptr[int(index)], self._csr.indptr[int(index) + 1]
        edges = self._csr.indices[begin:end]
        amplitudes = self._csr.data[begin:end]
        return edges, amplitudes

    def rank_states(self, last_approximation: np.ndarray, energy: float,
                    new_states: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Johann's method, evaluated for every candidate at once.

        Returns (energies, alphas, betas): the energy the estimator would reach
        if the candidate were added, and the normalized coefficients of
        v_{i+1} = alpha * v_i + beta * psi_{i+1}. Lower energy is better.
        Assumes v_i . psi_{i+1} = 0.
        """
        states = np.asarray(new_states, dtype=np.int64)
        if states.size == 0:
            return (np.empty(0, dtype=float),) * 3

        # phi_s . v_i, one sparse mat-vec for the whole batch.
        overlaps = self._csr[states] @ last_approximation
        diagonal = self._diagonal[states]
        gamma = np.sqrt((energy - diagonal) ** 2 + 4.0 * np.abs(overlaps) ** 2)

        alpha = energy - diagonal - gamma
        beta = 2.0 * overlaps
        norm = np.sqrt(np.abs(alpha) ** 2 + np.abs(beta) ** 2)

        return 0.5 * (energy + diagonal - gamma), alpha / norm, beta / norm

    def imaginary_time_weights(self, states: np.ndarray, couplings: np.ndarray,
                               anchor_energy: float, tau: float) -> np.ndarray:
        """
        Imaginary-time weight q(x) of every candidate at once.

        Treats the anchor and the candidate x as a two-level system with
        detuning Delta = H_xx - E_alpha and coupling beta = 2 H_xl, and returns
        the weight on x after evolving the anchor for imaginary time ``tau``:

            Omega = sqrt(Delta^2 + |beta|^2),   t = tanh(tau * Omega / 2),
            q(x)  = |beta t|^2 / ((Omega + t Delta)^2 + |beta t|^2).

        Larger is better. Only |H_xl| enters, so the row of H read off the last
        state can be used directly regardless of the Hermitian conjugation.
        """
        states = np.asarray(states, dtype=np.int64)
        if states.size == 0:
            return np.empty(0, dtype=float)

        beta = 2.0 * np.abs(couplings)
        delta = self._diagonal[states] - anchor_energy
        omega = np.sqrt(delta ** 2 + beta ** 2)
        t = np.tanh(0.5 * tau * omega)
        numerator = (beta * t) ** 2
        return numerator / ((omega + t * delta) ** 2 + numerator)

    def johanns_method(self, last_approximation: np.ndarray, energy: float, index: int) -> float:
        """Single-candidate form of ``rank_states``, kept for direct callers."""
        return float(self.rank_states(last_approximation, energy, [index])[0])

    def project_hamiltonian(self, pool) -> np.ndarray:
        """
        Project the Hamiltonian onto the subspace spanned by the states in the pool.

        Only used by external callers now; the protocol itself grows the block
        incrementally through ``self.projection``.
        """
        pool = np.asarray(pool, dtype=np.int64)
        return self._csr[pool][:, pool].toarray()

    # ------------------------------------------------------------------ #
    # Diagonalization
    # ------------------------------------------------------------------ #

    def subspace_fidelity(self, block: np.ndarray, target: np.ndarray) -> float:
        """
        Fidelity of the pool, see ``Subspace.lowest_eigenspace_fidelity``. A
        method, like ``lowest_eigenpair``, so that callers that only want the
        selection can stub it out.
        """
        return lowest_eigenspace_fidelity(block, target)

    def lowest_eigenpair(self, projected_hamiltonian: np.ndarray,
                         previous_vector: np.ndarray | None = None):
        """
        Lowest eigenpair of the projected Hamiltonian.

        Purely a speed-up for the metric -- the eigenpair returned is the one
        ``eigh`` would give, so the protocol itself is unchanged. Two routes:

        * Small pools: ``eigh`` restricted to the single lowest eigenpair.
        * Large pools: since the pool grows by one basis state appended at the
          end, the previous eigenvector padded with one entry is an excellent
          starting guess, so a warm-started LOBPCG solve converges in a few
          iterations instead of costing a full O(k^3) diagonalization.

        The warm-started result is accepted only if its residual is tight;
        otherwise we fall back to the exact solve. A rejection costs the
        iterative solve *and* the exact one, so after ``warm_start_patience``
        consecutive rejections the warm route is switched off for the remainder
        of the run rather than paying that penalty on every iteration -- whether
        LOBPCG converges here depends on the spectral gap of this particular
        Hamiltonian, which is not known in advance but shows itself immediately.
        """
        size = projected_hamiltonian.shape[0]

        # LOBPCG falls back to a dense solve (and warns) on very small blocks,
        # so the warm route needs a floor regardless of the configured threshold.
        if (previous_vector is not None
                and self._warm_start_enabled
                and previous_vector.shape[0] == size - 1
                and size >= max(self.warm_start_threshold, 8)):
            self.warm_starts_attempted += 1
            guess = np.zeros((size, 1), dtype=projected_hamiltonian.dtype)
            guess[: size - 1, 0] = previous_vector
            # The freshly added direction is what we are testing, so seed it weakly
            # rather than with zero, which LOBPCG could never rotate into.
            guess[size - 1, 0] = 1e-3
            try:
                # Keep tol comfortably tighter than the acceptance gate below.
                # A looser tol is a false economy: LOBPCG then fails the gate and we
                # pay for the iterative solve *and* the exact fallback (measured:
                # tol=1e-6 is slower than never warm-starting at all). maxiter is
                # deliberately modest for the same reason -- a run that has not
                # converged by then is not about to, and the fallback is waiting.
                values, vectors = lobpcg(projected_hamiltonian, guess, largest=False,
                                         tol=1e-9, maxiter=50)
                value = float(np.real(values[0]))
                vector = vectors[:, 0]
                residual = np.linalg.norm(projected_hamiltonian @ vector - value * vector)
                # Relative gate: an absolute 1e-8 is unreachable once the energy
                # scale of the block grows, which turned every large-pool
                # iteration into a guaranteed double solve.
                if np.isfinite(residual) and residual <= 1e-8 * max(1.0, abs(value)):
                    self.warm_starts_accepted += 1
                    self._warm_start_failures = 0
                    return value, vector
            except Exception:
                pass  # fall through to the exact solve

            self._warm_start_failures += 1
            if self._warm_start_failures >= self.warm_start_patience:
                self._warm_start_enabled = False

        return lowest_eigenpair(projected_hamiltonian)

    # ------------------------------------------------------------------ #
    # Running
    # ------------------------------------------------------------------ #

    def sweep(self, target_fidelities, correct_state: np.ndarray,
              initial_state_index: int) -> np.ndarray:
        """
        Pool size at which each of ``target_fidelities`` is first reached.

        BARK is deterministic and its trajectory does not depend on the target:
        the sequence of pooled states for a given initial state is fixed, and the
        target only decides where to stop reading it. Running the protocol once
        per fidelity therefore recomputed the same prefix over and over. This
        walks the sequence once, up to the strictest target, and records every
        crossing on the way.

        Returns one pool size per entry of ``target_fidelities``, in the order
        given, with ``np.inf`` for any target that was never reached.
        """
        targets = np.atleast_1d(np.asarray(target_fidelities, dtype=float))
        order = np.argsort(targets, kind="stable")
        sorted_targets = targets[order]
        sorted_results = np.full(sorted_targets.size, np.inf)
        if sorted_targets.size == 0:
            return sorted_results

        initial_state_index = int(initial_state_index)
        projection = self.projection
        projection.reset()
        projection.extend([initial_state_index])

        # Re-enable the warm-start route for each run: whether it pays off is a
        # property of this Hamiltonian and this trajectory, not of the object.
        self._warm_start_enabled = True
        self._warm_start_failures = 0

        pool_states = {initial_state_index}
        last_approximation = np.zeros(self.dimension, dtype=complex)
        last_approximation[initial_state_index] = 1.0  # Start with the initial state
        energy = float(self._diagonal[initial_state_index])

        memory = {}          # state -> best (lowest) potential seen so far
        queue = []           # heap of (potential, state), lazily invalidated
        last_state = initial_state_index
        previous_vector = None  # warm start for the next diagonalization
        next_target = 0

        while next_target < sorted_targets.size:
            # Remove states that are already in the pool from the new states.
            # ``pool_states`` is a set: the list membership test this replaces was
            # O(pool) per candidate, i.e. O(P^2 * nnz_per_row) over a whole run.
            candidates = [state for state in self.apply_hamiltonian(last_state)
                          if state not in pool_states]

            potentials = self.rank_states(last_approximation, energy, candidates)

            # Update memory with new states and their potentials
            for state, potential in zip(candidates, potentials):
                state = int(state)
                potential = float(potential)
                if state not in memory or potential < memory[state]:
                    memory[state] = potential
                    heapq.heappush(queue, (potential, state))

            # Take the state with the lowest potential as potential is a proxy for
            # energy lowering. The heap replaces a linear scan over a dict that
            # grows to O(N) entries; stale pushes are discarded on the way out.
            # Ties go to the smallest state, see ``pop_best``.
            best = pop_best(queue, memory)

            # No new states were found: every remaining target is unreachable.
            if best is None:
                break
            last_state = best[1]

            pool_states.add(last_state)
            projection.extend([last_state])

            # Diagonalize the projected Hamiltonian to find the ground state.
            # The pool grows by one state appended at the end, so the previous
            # ground state is a valid warm start for the enlarged block.
            energy, ground_state_vector = self.lowest_eigenpair(projection.block,
                                                                previous_vector)
            previous_vector = ground_state_vector
            # The pool only grows, so its previous entries are a prefix of the
            # current ones and this assignment overwrites the entire support --
            # no need to re-zero a length-N vector every iteration.
            last_approximation[projection.pool] = ground_state_vector

            # Calculate fidelity with the correct state. Only the pooled entries
            # of the approximation are non-zero, so this is an O(k) inner product
            # rather than an O(N) one.
            fidelity = self.subspace_fidelity(projection.block,
                                              correct_state[projection.pool])

            while (next_target < sorted_targets.size
                   and fidelity >= sorted_targets[next_target]):
                sorted_results[next_target] = projection.size
                next_target += 1

        results = np.empty_like(sorted_results)
        results[order] = sorted_results
        return results

    def full_bark_run(self, correct_state: np.ndarray, initial_state_index: int,
                      max_pool_size: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Run the BARK protocol until all reachable states are pooled.

        Returns ``(pool_sizes, fidelities)``, one entry per added state, so the
        run can be read at any budget with ``fidelity_at_budget``.
        ``max_pool_size`` stops the run early, which is what keeps a full run
        affordable at larger system sizes; unlike SKQD, BARK adds exactly one
        state per iteration and therefore lands on the budget exactly.
        """
        initial_state_index = int(initial_state_index)
        projection = self.projection
        projection.reset()
        projection.extend([initial_state_index])

        # Re-enable the warm-start route for each run: whether it pays off is a
        # property of this Hamiltonian and this trajectory, not of the object.
        self._warm_start_enabled = True
        self._warm_start_failures = 0

        pool_states = {initial_state_index}
        last_approximation = np.zeros(self.dimension, dtype=complex)
        last_approximation[initial_state_index] = 1.0  # Start with the initial state

        johanns_approximation = np.zeros(self.dimension, dtype=complex)
        johanns_approximation[initial_state_index] = 1.0  # Start with the initial state

        energy = float(self._diagonal[initial_state_index])
        # Energy of Johann's approximation, which is what the ranking uses; the
        # ED energy below is only a metric.
        new_energy = energy

        memory = {}          # state -> best (lowest) potential seen so far
        queue = []           # heap of (potential, state), lazily invalidated
        last_state = initial_state_index
        previous_vector = None  # warm start for the next diagonalization

        pool_sizes = []
        fidelities = []

        while max_pool_size is None or projection.size < max_pool_size:
            # Remove states that are already in the pool from the new states.
            candidates = [state for state in self.apply_hamiltonian(last_state)
                          if state not in pool_states]

            potentials, alphas, betas = self.rank_states(johanns_approximation, new_energy, candidates)

            # Update memory with new states and their potentials
            for state, potential in zip(candidates, potentials):
                state = int(state)
                potential = float(potential)
                if state not in memory or potential < memory[state]:
                    memory[state] = potential
                    heapq.heappush(queue, (potential, state))

            # Take the state with the lowest potential as potential is a proxy for
            # energy lowering. The heap replaces a linear scan over a dict that
            # grows to O(N) entries; stale pushes are discarded on the way out.
            last_state = None
            if self.stochastic and memory:
                # Sample from memory with probability proportional to |potential - current energy|.
                weights = np.abs(np.fromiter(memory.values(), dtype=float) - new_energy)
                last_state = int(np.random.choice(list(memory), p=weights / weights.sum() if weights.sum() > 0 else None))
                del memory[last_state]
            if last_state is None:
                # Lowest potential; ties go to the smallest state, see ``pop_best``.
                best = pop_best(queue, memory)
                last_state = None if best is None else best[1]

            # No new states were found: every remaining target is unreachable.
            if last_state is None:
                break

            new_energy, alpha, beta = self.rank_states(johanns_approximation, new_energy, [last_state])
            alpha, beta = float(alpha[0]), float(beta[0])

            # Calculate Johann's approximation as alpha * current_approximation + beta * new_state. This is the same as the eigenvector of the projected Hamiltonian, but cheaper to compute and sufficient for ranking.
            new_state = np.zeros(self.dimension, dtype=complex)
            new_state[last_state] = 1.0
            johanns_approximation = alpha * johanns_approximation + beta * new_state

            pool_states.add(last_state)
            projection.extend([last_state])

            # Diagonalize the projected Hamiltonian to find the ground state.
            # The pool grows by one state appended at the end, so the previous ground state is a valid warm start for the enlarged block.
            energy, ground_state_vector = self.lowest_eigenpair(projection.block, previous_vector)
            previous_vector = ground_state_vector
            # The pool only grows, so its previous entries are a prefix of the current ones and this assignment overwrites the entire support -- no need to re-zero a length-N vector every iteration.
            last_approximation[projection.pool] = ground_state_vector
            
            # Calculate fidelity with the correct state. Only the pooled entries of the approximation are non-zero, so this is an O(k) inner product rather than an O(N) one.
            # Then save the fidelity for each pool size
            pool_sizes.append(projection.size)
            fidelities.append(self.subspace_fidelity(projection.block,
                                                     correct_state[projection.pool]))

        return np.array(pool_sizes), np.array(fidelities)

    def simplified_bark_run(self, correct_state: np.ndarray, initial_state_index: int,
                            max_pool_size: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Run a simplified version of BARK where rank states is simply the amplitude after applying the Hamiltonian to the last state. This is a simplified version of BARK that does not use Johann's method.

        Returns ``(pool_sizes, fidelities)`` like ``full_bark_run``.
        """

        initial_state_index = int(initial_state_index)
        projection = self.projection
        projection.reset()
        projection.extend([initial_state_index])

        # Re-enable the warm-start route for each run: whether it pays off is a
        # property of this Hamiltonian and this trajectory, not of the object.
        self._warm_start_enabled = True
        self._warm_start_failures = 0

        pool_states = {initial_state_index}
        last_approximation = np.zeros(self.dimension, dtype=complex)
        last_approximation[initial_state_index] = 1.0  # Start with the initial state
        energy = float(self._diagonal[initial_state_index])

        memory = {}          # state -> best (lowest) potential seen so far
        queue = []           # heap of (potential, state), lazily invalidated
        last_state = initial_state_index
        previous_vector = None  # warm start for the next diagonalization

        pool_sizes = []
        fidelities = []

        while max_pool_size is None or projection.size < max_pool_size:
            # Remove states that are already in the pool from the new states.
            # The potential is *minus* the coupling: the selection below keeps
            # the smallest potential, because for Johann's method that is the
            # lowest energy estimate. Here a *large* |H[s, s']| is what marks a
            # promising state, so the sign has to be flipped -- ranking by
            # |amplitude| directly would pick the weakest-coupled state on the
            # frontier every time and make this baseline artificially bad.
            candidates = [(state, -np.abs(amplitude)) for state, amplitude in zip(*self.apply_hamiltonian_with_amplitudes(last_state)) if state not in pool_states]

            # Update memory with new states and their potentials
            for state, potential in candidates:
                state = int(state)
                potential = float(potential)
                if state not in memory or potential < memory[state]:
                    memory[state] = potential
                    heapq.heappush(queue, (potential, state))

            # Take the state with the lowest potential as potential is a proxy for
            # energy lowering. The heap replaces a linear scan over a dict that
            # grows to O(N) entries; stale pushes are discarded on the way out.
            last_state = None
            if self.stochastic and memory:
                # Sample from memory with probability proportional to |amplitude| (= -potential).
                weights = -np.fromiter(memory.values(), dtype=float)
                last_state = int(np.random.choice(list(memory), p=weights / weights.sum() if weights.sum() > 0 else None))
                del memory[last_state]
            if last_state is None:
                # Lowest potential; ties go to the smallest state, see ``pop_best``.
                best = pop_best(queue, memory)
                last_state = None if best is None else best[1]

            # No new states were found: every remaining target is unreachable.
            if last_state is None:
                break

            pool_states.add(last_state)
            projection.extend([last_state])

            # Diagonalize the projected Hamiltonian to find the ground state.
            # The pool grows by one state appended at the end, so the previous ground state is a valid warm start for the enlarged block.
            energy, ground_state_vector = self.lowest_eigenpair(projection.block, previous_vector)
            previous_vector = ground_state_vector
            # The pool only grows, so its previous entries are a prefix of the current ones and this assignment overwrites the entire support -- no need to re-zero a length-N vector every iteration.
            last_approximation[projection.pool] = ground_state_vector
            
            # Calculate fidelity with the correct state. Only the pooled entries of the approximation are non-zero, so this is an O(k) inner product rather than an O(N) one.
            # Then save the fidelity for each pool size
            pool_sizes.append(projection.size)
            fidelities.append(self.subspace_fidelity(projection.block,
                                                     correct_state[projection.pool]))

        return np.array(pool_sizes), np.array(fidelities)

    def imaginary_time_bark_run(self, correct_state: np.ndarray, initial_state_index: int,
                                max_pool_size: int | None = None,
                                tau: float = 0.3,
                                budgets: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Run Imaginary-Time BARK.

        The anchor energy is E_alpha = min_{a in P} H_aa over the current pool P.
        Every neighbour x of the last pooled state l (x not in P, H_xl != 0) is
        scored with ``imaginary_time_weights`` and its memory entry is updated
        as C(x) = max(C(x), q(x)). The next state is argmax_x C(x); it is
        removed from C and added to P. With ``stochastic=True`` the next state is
        instead sampled with probability proportional to C(x).

        Returns ``(pool_sizes, fidelities)`` like ``full_bark_run``. The selection
        never reads the diagonalization, so with ``budgets`` the run skips it and
        the fidelity is computed afterwards, exactly (``eigh``), only at the pool
        sizes ``fidelity_at_budget`` reads at those budgets and at the final pool
        -- as ``SKQD.full_skqd_run`` does.
        """
        initial_state_index = int(initial_state_index)
        projection = self.projection
        projection.reset()
        projection.extend([initial_state_index])

        # Re-enable the warm-start route for each run: whether it pays off is a
        # property of this Hamiltonian and this trajectory, not of the object.
        self._warm_start_enabled = True
        self._warm_start_failures = 0

        pool_states = {initial_state_index}
        last_approximation = np.zeros(self.dimension, dtype=complex)
        last_approximation[initial_state_index] = 1.0  # Start with the initial state

        # E_alpha = min_{a in P} H_aa. The pool only grows, so a running minimum
        # updated with each newly pooled state is exact.
        anchor_energy = float(self._diagonal[initial_state_index])

        memory = {}          # state -> -C(x), minus the largest weight seen so far
        queue = []           # heap of (-C(x), state), lazily invalidated
        last_state = initial_state_index
        previous_vector = None  # warm start for the next diagonalization

        pool_sizes = []
        fidelities = []

        while max_pool_size is None or projection.size < max_pool_size:
            # Neighbours x of the last state with x not in P and H_xl != 0.
            edges, couplings = self.apply_hamiltonian_with_amplitudes(last_state)
            keep = np.fromiter((state not in pool_states for state in edges.tolist()),
                               dtype=bool, count=edges.size) & (couplings != 0)
            candidates = edges[keep]
            weights = self.imaginary_time_weights(candidates, couplings[keep],
                                                  anchor_energy, tau)

            # C(x) = max(C(x), q(x)), kept as -C(x) so that lower is better
            for state, weight in zip(candidates.tolist(), weights.tolist()):
                if state not in memory or -weight < memory[state]:
                    memory[state] = -weight
                    heapq.heappush(queue, (-weight, state))

            # x' = argmax_x C(x), ties to the smallest state (``pop_best``); it
            # is removed from C.
            last_state = None
            if self.stochastic and memory:
                # Sample from memory with probability proportional to C(x).
                sample_weights = -np.fromiter(memory.values(), dtype=float)
                total = sample_weights.sum()
                last_state = int(np.random.choice(list(memory), p=sample_weights / total if total > 0 else None))
                del memory[last_state]
            if last_state is None:
                best = pop_best(queue, memory)
                last_state = None if best is None else best[1]

            # No new states were found: every remaining target is unreachable.
            if last_state is None:
                break

            pool_states.add(last_state)
            projection.extend([last_state])
            anchor_energy = min(anchor_energy, float(self._diagonal[last_state]))
            pool_sizes.append(projection.size)
            if budgets is not None:
                continue

            # Diagonalize the projected Hamiltonian to find the ground state.
            # The pool grows by one state appended at the end, so the previous ground state is a valid warm start for the enlarged block.
            energy, ground_state_vector = self.lowest_eigenpair(projection.block, previous_vector)
            previous_vector = ground_state_vector
            # The pool only grows, so its previous entries are a prefix of the current ones and this assignment overwrites the entire support -- no need to re-zero a length-N vector every iteration.
            last_approximation[projection.pool] = ground_state_vector

            # Calculate fidelity with the correct state. Only the pooled entries of the approximation are non-zero, so this is an O(k) inner product rather than an O(N) one.
            fidelities.append(self.subspace_fidelity(projection.block,
                                                     correct_state[projection.pool]))

        if budgets is None or not pool_sizes:
            return np.array(pool_sizes), np.array(fidelities)
        sizes = np.array(pool_sizes)
        reached = np.searchsorted(sizes, budgets, side="right")
        wanted = np.unique(np.append(sizes[reached[reached > 0] - 1], sizes[-1]))
        for size in wanted:
            fidelities.append(self.subspace_fidelity(projection.prefix_block(int(size)),
                                                     correct_state[projection.pool[:size]]))
        return wanted, np.array(fidelities)

    def test_run(self, target_fidelity: float, correct_state: np.ndarray,
                 initial_state_index: int):
        """
        Run the BARK protocol until the target fidelity is reached.

        Returns the pool size at that point, or ``np.inf`` if the protocol ran
        out of reachable states first.
        """
        pool_size = self.sweep([target_fidelity], correct_state, initial_state_index)[0]
        return pool_size if not np.isfinite(pool_size) else int(pool_size)
