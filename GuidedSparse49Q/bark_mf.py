"""
Matrix-free BARK on a PauliHamiltonian (49 qubits, no 2^n objects anywhere).

Selection rules are line-for-line ports of BARK.py:
  * imaginary_time  -> BARK.imaginary_time_bark_run
  * energy          -> BARK.full_bark_run          (Johann's method)
  * amplitude       -> BARK.simplified_bark_run
In all three the pool trajectory does not depend on the exact diagonalization of
the projected block (that is only a metric there), so the runs here only record
the order in which states enter the pool; energies/fidelities are evaluated
afterwards at checkpoints (evaluate.py).
"""
from __future__ import annotations

import heapq
import sys
import time
from pathlib import Path

import numpy as np

from pauli_ham import PauliHamiltonian

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from BARK import pop_best  # noqa: E402  (the tie-break shared with BARK.py)


def _neighbours(H: PauliHamiltonian, state: int):
    nb, v = H.row(state)
    return nb.astype(np.int64), v


def it_weights(diag, couplings, anchor, tau):
    beta = 2.0 * np.abs(couplings)
    delta = diag - anchor
    omega = np.sqrt(delta ** 2 + beta ** 2)
    t = np.tanh(0.5 * tau * omega)
    num = (beta * t) ** 2
    return num / ((omega + t * delta) ** 2 + num)


def imaginary_time(H: PauliHamiltonian, x0: int, budget: int, tau: float = 0.3,
                   log_every: int = 0):
    pool = [int(x0)]
    in_pool = {int(x0)}
    anchor = float(H.diagonal([x0])[0])
    memory: dict[int, float] = {}
    queue: list = []
    last = int(x0)
    t0 = time.time()
    while len(pool) < budget:
        nb, v = _neighbours(H, last)
        keep = np.fromiter((s not in in_pool for s in nb.tolist()), dtype=bool, count=nb.size)
        cand, cpl = nb[keep], v[keep]
        if cand.size:
            w = it_weights(H.diagonal(cand.astype(np.uint64)), cpl, anchor, tau)
            for s, q in zip(cand.tolist(), w.tolist()):
                if s not in memory or -q < memory[s]:
                    memory[s] = -q
                    heapq.heappush(queue, (-q, s))
        best = pop_best(queue, memory)
        if best is None:
            break
        last = best[1]
        pool.append(last)
        in_pool.add(last)
        anchor = min(anchor, float(H.diagonal([last])[0]))
        if log_every and len(pool) % log_every == 0:
            print(f"  IT tau={tau}: pool {len(pool)}, frontier {len(memory)}, "
                  f"anchor {anchor:.4f}, {time.time()-t0:.0f}s", flush=True)
    return np.array(pool, dtype=np.uint64)


def amplitude(H: PauliHamiltonian, x0: int, budget: int, log_every: int = 0):
    pool = [int(x0)]
    in_pool = {int(x0)}
    memory: dict[int, float] = {}
    queue: list = []
    last = int(x0)
    while len(pool) < budget:
        nb, v = _neighbours(H, last)
        for s, a in zip(nb.tolist(), v.tolist()):
            if s in in_pool:
                continue
            p = -abs(a)
            if s not in memory or p < memory[s]:
                memory[s] = p
                heapq.heappush(queue, (p, s))
        best = pop_best(queue, memory)
        if best is None:
            break
        last = best[1]
        pool.append(last)
        in_pool.add(last)
        if log_every and len(pool) % log_every == 0:
            print(f"  AMP: pool {len(pool)}, frontier {len(memory)}", flush=True)
    return np.array(pool, dtype=np.uint64)


def energy(H: PauliHamiltonian, x0: int, budget: int, log_every: int = 0):
    """Johann's method (BARK.full_bark_run). Approximation kept as scale * vec."""
    pool = [int(x0)]
    pos = {int(x0): 0}
    vec = np.zeros(1024)
    vec[0] = 1.0
    scale = 1.0
    e = float(H.diagonal([x0])[0])
    memory: dict[int, float] = {}
    queue: list = []
    last = int(x0)

    def rank(states):
        states = np.asarray(states, dtype=np.int64)
        nb, v = H.rows(states.astype(np.uint64))
        nb = nb.astype(np.int64)
        ov = np.zeros(states.size)
        for i in range(states.size):
            acc = 0.0
            for s, h in zip(nb[i].tolist(), v[i].tolist()):
                if h != 0.0:
                    j = pos.get(s)
                    if j is not None:
                        acc += h * vec[j]
            ov[i] = acc * scale
        d = H.diagonal(states.astype(np.uint64))
        g = np.sqrt((e - d) ** 2 + 4.0 * ov ** 2)
        al = e - d - g
        be = 2.0 * ov
        nm = np.sqrt(al ** 2 + be ** 2)
        return 0.5 * (e + d - g), al / nm, be / nm

    while len(pool) < budget:
        nb, v = _neighbours(H, last)
        cand = [s for s in nb.tolist() if s not in pos]
        if cand:
            pot, _, _ = rank(cand)
            for s, p in zip(cand, pot.tolist()):
                if s not in memory or p < memory[s]:
                    memory[s] = p
                    heapq.heappush(queue, (p, s))
        best = pop_best(queue, memory)
        if best is None:
            break
        last = best[1]
        ne, al, be = rank([last])
        ne, al, be = float(ne[0]), float(al[0]), float(be[0])
        # approx <- al * approx + be * e_last
        scale *= al
        if len(pool) >= vec.size:
            vec = np.concatenate([vec, np.zeros(vec.size)])
        vec[len(pool)] = be / scale if scale != 0 else 0.0
        if abs(scale) < 1e-100 or abs(scale) > 1e100 or scale == 0:
            vec[: len(pool) + 1] *= scale
            scale = 1.0
        pos[last] = len(pool)
        pool.append(last)
        e = ne
        if log_every and len(pool) % log_every == 0:
            print(f"  EN: pool {len(pool)}, frontier {len(memory)}, est E {e:.5f}", flush=True)
    return np.array(pool, dtype=np.uint64)


def imaginary_time_stochastic(H: PauliHamiltonian, x0: int, budget: int, tau: float = 0.3,
                              rng=None):
    """Stochastic IT-BARK: next state sampled with probability proportional to C(x)."""
    rng = np.random.default_rng(rng)
    pool = [int(x0)]
    in_pool = {int(x0)}
    anchor = float(H.diagonal([x0])[0])
    keys = np.zeros(1 << 16, dtype=np.int64)
    w = np.zeros(1 << 16)
    where: dict[int, int] = {}
    size = 0
    last = int(x0)
    while len(pool) < budget:
        nb, v = _neighbours(H, last)
        keep = np.fromiter((s not in in_pool for s in nb.tolist()), dtype=bool, count=nb.size)
        cand, cpl = nb[keep], v[keep]
        if cand.size:
            q = it_weights(H.diagonal(cand.astype(np.uint64)), cpl, anchor, tau)
            for s, qq in zip(cand.tolist(), q.tolist()):
                j = where.get(s)
                if j is None:
                    if size == keys.size:
                        keys = np.concatenate([keys, np.zeros_like(keys)])
                        w = np.concatenate([w, np.zeros_like(w)])
                    keys[size] = s
                    w[size] = qq
                    where[s] = size
                    size += 1
                elif qq > w[j]:
                    w[j] = qq
        if size == 0:
            break
        c = np.cumsum(w[:size])
        j = int(np.searchsorted(c, rng.random() * c[-1], side="right"))
        j = min(j, size - 1)
        last = int(keys[j])
        # swap-remove
        size -= 1
        keys[j], w[j] = keys[size], w[size]
        where[int(keys[j])] = j
        del where[last]
        pool.append(last)
        in_pool.add(last)
        anchor = min(anchor, float(H.diagonal([last])[0]))
    return np.array(pool, dtype=np.uint64)
