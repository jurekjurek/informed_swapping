# Imaginary-time BARK counterexample: cost scaling

The counterexample of `counter_example_imaginary_bark.pdf`, run with the
repository's `BARK.imaginary_time_bark_run` (deterministic and with
`stochastic=True`) and `SKQD.sweep` for tree depths m = 2 … 10, each at its
best and its worst time step.

![cost scaling](cost_scaling.png)

**Result.** Imaginary-time BARK needs the whole Hilbert space, K = 2^(m+1) + 2,
at every τ. It picks y second-to-last and c last, as the PDF predicts:
q_y < q_tree for every τ, so the tree is exhausted first. Its best and worst τ
therefore coincide. SKQD at its best t needs about 8–9 bitstrings at every m.
At its worst t (between 0.5 and 10) it floods the pool with tree vertices and
needs about 25–100 % of the space, which also grows exponentially in m.

Stochastic IT-BARK lies in between.
- **Best τ (small, 0.001–0.016):** the typical run escapes, with a median of
  about 40 bitstrings at m = 10. The mean still grows exponentially: 298 of
  2050 at m = 10, roughly D^(3/4).
  - At small τ, q ≈ τ² |H_xl|², so y carries a quarter of the weight of one
    tree vertex. It competes with a frontier that grows by one vertex per step.
  - This gives a heavy tail of runs that find y only late; the 10–90 % band
    reaches up to 943 at m = 10.
- **Worst τ (0.4–4):** y's weight falls to order 1/m² of a tree vertex's, and
  the cost is essentially the whole space, as for the deterministic version.

## Setup

**Hamiltonian.** The tree is stored in heap order: s = 0, and the children of
vertex i are 2i + 1 and 2i + 2. These are followed by a, y and c. Every tree
edge has coupling −1, and the tree vertices and a have diagonal energy 0.
(|s⟩ − |a⟩)/√2 is decoupled from the tree, so the ground state lives on
{s, a, y, c} only. This is checked in `results/summary.json`, together with
the gap (≈ 6.8) and the weights of the four states.

**Cost.** The cost is the number of bitstrings K at which the subspace first
reaches F ≥ 1 − 10⁻¹⁰. That threshold is only met once all of s, a, y and c are
pooled. A looser target would not work here: c alone carries 97–99 % of the
ground state, so a target like F ≥ 0.99 would count runs without the gateway y
as successful for m ≥ 10. The number of SKQD measurements is also recorded,
in `results/skqd_*.csv`.

**Imaginary-time BARK.** The run is deterministic and is repeated at 26
log-spaced τ in [10⁻³, 10²].
- **Speed-ups:** the per-step diagonalization is skipped, because it is only a
  metric and the selection never reads it. The fidelity is then computed
  exactly on the recorded pool.
- **Early stop:** a run stops once s, a, y and c are all pooled. The projected
  Hamiltonian then has the exact ground state as its lowest eigenvector, so
  F = 1 from there on.
- **Check:** for m ≤ 6 and τ ∈ {10⁻³, 0.3, 100}, the selection order and the
  cost are identical to the unmodified run.

**Stochastic imaginary-time BARK.** This is `BARK(..., stochastic=True)`, which
samples the next bitstring with probability C(x) / Σ C. It uses the same τ grid
and the same speed-ups as the deterministic run.
- **Choosing best and worst τ:** as for SKQD's t below, by the mean over 30
  seeds, then re-run on 100 fresh seeds.
- **Check:** with the same seeds, the selection order and the cost are
  identical to the unmodified run (m ≤ 6).

**SKQD.**
- **Shots:** 100 shots per application of U(t), with at most 10,000
  applications.
- **t grid:** 37 log-spaced values in [10⁻³, 10].
  - This extends the range of the project's own SKQD tuning, [0.02, 10],
    downwards. The cost keeps falling below 0.02 and only levels off around
    t = 0.001–0.002.
  - With the original range, the "best" t would sit on the grid's edge. At
    m = 10 that edge costs a mean of about 140 bitstrings, where the plateau
    costs 9.
- **Choosing best and worst t:** each is the t with the lowest or highest mean
  K over 30 seeds. It is then re-run on 100 fresh seeds, so the drawn curve is
  not the noise it was selected on.
- **Why the mean:** at some t the cost is bimodal. Either c is drawn within a
  few applications, or only after the tree has flooded the pool. The median of
  such a distribution jumps between the two modes.
- **Figure:** for both sampling protocols, lines are the mean over the 100
  seeds and the band is their 10–90 % range.

## Numbers

Mean K, with the chosen time step in brackets. For stochastic IT-BARK the
median is given as well, because its distribution is heavy-tailed.

| m | D = 2^(m+1)+2 | IT-BARK (every τ) | Stoch. IT-BARK best τ: mean / median | Stoch. IT-BARK worst τ | SKQD best t | SKQD worst t |
|---|---|---|---|---|---|---|
| 2 | 10 | 10 | 8.4 / 9.5 (0.016) | 9.0 (0.40) | 8.3 (0.0028) | 10.0 (0.77) |
| 4 | 34 | 34 | 20.3 / 22 (0.016) | 32.4 (1.6) | 8.5 (0.0028) | 33.3 (4.6) |
| 6 | 130 | 130 | 49.9 / 27.5 (0.001) | 122 (4.0) | 8.3 (0.0013) | 105 (2.8) |
| 8 | 514 | 514 | 127 / 40 (0.004) | 477 (1.0) | 8.3 (0.0013) | 245 (7.7) |
| 10 | 2050 | 2050 | 298 / 40.5 (0.004) | 1963 (1.6) | 8.9 (0.0028) | 518 (0.46) |

Every m is in `results/summary.json` under `curves`.

**Measurements.** SKQD's low bitstring count at the best t is bought with
measurements. At that t it needs a median of 5,600–15,000 shots (about 55–150
applications of U(t)), against 200–7,600 at the worst t. The bitstring
count is what this comparison and the other counterexample folders measure.

**Difference from the PDF's SKQD.** The PDF argues for SKQD sampling a single
time t = 1/m. This repository's SKQD samples the Krylov sequence U(t)^k |s⟩ at
times t, 2t, 3t, … instead. At later times the half of |s⟩ that lies in the
tree sector, (|s⟩ + |a⟩)/√2, spreads through the tree. That is why only small t
keeps the tree out of the pool.

## Run

From the repository root (about 6 minutes, of which 4 are the stochastic
IT-BARK runs, spread over all cores; it writes only into this folder):

```bash
PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg python couterexample/imaginary_time_bark/it_bark_counterexample.py
PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg python couterexample/imaginary_time_bark/it_bark_counterexample.py --plot-only
```

## Files

* `it_bark_counterexample.py`: the Hamiltonian, the study and the figure
* `cost_scaling.png` / `.pdf`: the figure
* `results/it_bark_tau_scan.csv`: IT-BARK cost and position of y, per m and τ
* `results/it_bark_check.csv`: skipped against unmodified diagonalization,
  for both IT-BARK versions
* `results/stochastic_it_bark_tau_scan.csv`: stochastic IT-BARK cost per m, τ
  and scan seed
* `results/stochastic_it_bark_best_worst.csv`: stochastic IT-BARK at the
  chosen best and worst τ, 100 fresh seeds each
* `results/skqd_t_scan.csv`: SKQD per m, t and scan seed (cost, applications,
  measurements)
* `results/skqd_best_worst.csv`: SKQD at the chosen best and worst t, 100
  fresh seeds each
* `results/summary.json`: Hamiltonian properties, checks and the plotted
  curves
