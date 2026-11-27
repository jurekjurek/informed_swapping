# Probability of sampling the necessary bitstring

**Hypothesis.** Stochastic BARK does not get stuck like the deterministic
versions, but it is still worse than SKQD on the counterexamples. This is
because the probability it gives the one bitstring the ground state needs is
smaller than SKQD's.

**Result.** Confirmed for stochastic amplitude-BARK in both counterexamples and
for stochastic energy-BARK in the m = 9 example. For stochastic energy-BARK in
the top-level counterexample the hypothesis does not hold: it gives the key a
higher probability than SKQD does and finds it as early (K ≤ 3). For stochastic
imaginary-time BARK (`imaginary_time_bark_run`, τ = 0.3) it holds in neither
example: it pools the key as early as SKQD or earlier in both (median K = 2 in
the top-level counterexample, K = 5 in the m = 9 example).

The mechanism is not the same in the two examples:

* **Top-level counterexample:** a single draw has about the same chance as an
  SKQD shot at the start. The probability then gets diluted as BARK's frontier
  grows, and BARK takes only one draw per step.
* **m = 9 example:** BARK gives the key a probability of exactly zero until the
  path to it is open.

Imaginary-time BARK escapes both mechanisms because its weight
q(x) ≈ (|H_xl| / ΔE)² falls off with the candidate's energy above the anchor
ΔE = H_xx − min_P H_aa. The many high-energy frontier states (ΔE = 81, or the
penalized hypercube states of the m = 9 Hamiltonian) therefore barely dilute the
low-energy key, and in the m = 9 example the path s → y → d is low in energy
too, so it opens in two steps.

![key sampling probability](key_sampling_probability.png)

## Setup

Two Hamiltonians from the parent folder. Each has one *key* bitstring that the
parent runs need for their fidelity threshold:

| case | Hamiltonian | start | key | why it is necessary |
|---|---|---|---|---|
| `transverse_field` | `-0.5 X_0 + Σ_{i≥1} (81 |1⟩⟨1|_i − X_i)` (`counterexample.py`) | `|0⟩^10` | `|0…01⟩` (index 1) | carries about half of the ground state; F ≥ 0.995 needs it |
| `energy_bark_m9` | sparse m = 9 Hamiltonian (`energy_bark_counterexample`) | `s` | `c` (index 515) | carries 69 % of the ground state; F > 1/2 needs it |

SKQD settings are those of the parent runs: t = 0.5 with 128 shots per step,
and t = 1.5 with 200 shots per step.

**Stochastic BARK.** This uses the unmodified `BARK(..., stochastic=True)`, with
all three rules (`full_bark_run`, `simplified_bark_run` and
`imaginary_time_bark_run`; the last samples with probability ∝ C(x)). The script wraps
`np.random.choice` during a run. Every call of it is BARK's selection of the next
state, so the wrapper reads off the probability p_t that BARK gives the key at
step t.

* **Unmodified runs** (1000 seeds per rule) pass the call through unchanged.
  They give the subspace dimension K at which the key enters. For the m = 9
  case they also give the dimensions at which `y` and `d` enter, because BARK
  can reach `c` only along s → y → d → c.
* **Key-excluded runs** (1000 seeds per rule) draw from the same distribution
  with the key's weight removed. Such a run continues exactly like one that has
  not found the key yet. This gives p_t at every step, without thinning out as
  runs find the key.

**SKQD.**
* *Per shot:* |⟨key|U(t)^k|b_0⟩|², taken from `SKQD._trajectory`. In the
  m = 9 example it dips at steps 5 and 10 (to 0.0005 and 0.003), where U(t)^k
  happens to put little weight on `c`.
* *Per step:* 1 − (1 − p_k)^shots.
* *Entry dimension:* from SKQD's own `_draw` and pool, over 1000 seeds.

**Shortcut.** BARK's exact diagonalization of the projected block is skipped
here. It is only a metric, and the selection never reads it.

## Checks (`results/summary.json`)

All of these pass:

* Skipping the diagonalization does not change BARK's trajectory: the same
  states are selected, in the same order (seed-for-seed, 200 steps).
* **Unmodified runs vs. the parent runs.** The first 50 seeds of the unmodified
  runs are the parent folder's seeds. For all 50 seeds of every variant, the
  parent's fidelity reaches F ≥ 0.995 (top-level) or F > 1/2 (m = 9) exactly
  at the dimension where the key enters here. This confirms that the key is
  the bitstring the parent curves wait for.
* **SKQD vs. the parent run.** The parent SKQD seed reproduces the parent run's
  first pool size: 4 in the top-level example, 5 in the m = 9 example.
* **Key-excluded vs. unmodified runs.** The key-excluded runs predict the
  probability that the key is in the subspace as 1 − ⟨∏_{t<K}(1 − p_t)⟩. This
  agrees with the fraction of unmodified runs to within 0.001–0.038 (maximum
  over K), which is consistent with 1000-seed noise.

## Numbers

Probability that a draw or step selects the key. For BARK this is the mean over
key-excluded runs:

| | step 1 | step 10 | step 100 | key enters at K (median, 10–90 %) |
|---|---|---|---|---|
| **top-level counterexample** | | | | |
| SKQD, per shot | 0.061 | 0.36 | – | 3 (2–4) |
| SKQD, per step (128 shots) | 0.9997 | 1.0 | – | |
| Stochastic Energy-BARK | 0.82 | 0.39 | 0.22 | 2 (2–3) |
| Stochastic Amplitude-BARK | 0.053 | 0.0095 | 0.0022 | 187 (5–846) |
| Stochastic Imaginary-Time BARK | 0.94 | 0.93 | 0.94 | 2 (2–2) |
| deterministic Energy- / Amplitude- / Imaginary-Time BARK | | | | 2 / 513 / 2 |
| **m = 9 example** | | | | |
| SKQD, per shot | 0.050 | 0.0029 | – | 5 (5–5) |
| SKQD, per step (200 shots) | 1.0 | 0.44 | – | |
| Stochastic Energy-BARK | 0 | 0.079 | 0.73 | 22 (11–44) |
| Stochastic Amplitude-BARK | 0 | 0.0020 | 0.0012 | 396.5 (115–505) |
| Stochastic Imaginary-Time BARK | 0 | 1.0 | 1.0 | 5 (5–5) |
| deterministic Energy- / Amplitude- / Imaginary-Time BARK | | | | 516 / 516 / 5 |

**Top-level counterexample.**
* *Amplitude rule:* the key's first-step probability (0.5/9.5 ≈ 0.053) is the
  same as SKQD's per-shot probability (0.061). After that it decays roughly
  like 1/frontier: the key keeps weight 0.5, while each new frontier state adds
  weight 1. SKQD's per-shot probability instead grows, because qubit 0 rotates
  (0.06 → 0.99 by step 6), and SKQD takes 128 shots per step. Only 8 % of the
  amplitude-BARK runs have the key by SKQD's median dimension K = 3.
* *Energy rule:* gives the key 82 % at step 1 and has found it in every run by
  K = 3, as early as SKQD. In this example the hypothesis therefore does not
  hold for energy-BARK.
* *Imaginary-time rule:* the key has ΔE = 0 and weight q ≈ 0.022; each of the
  nine states with another qubit flipped has ΔE = 81 and q ≈ 1.5 × 10⁻⁴. The
  key therefore gets 94 % at step 1, and it keeps that share as the frontier
  grows, because every later frontier state is high in energy too. 95 % of
  the runs have it at K = 2 and all of them by K = 4, against SKQD's median
  K = 3.

**m = 9 example.**
* BARK gives `c` probability exactly zero until `d` is pooled, because `c`
  does not enter the frontier before that. SKQD samples `c` directly, with 5 %
  per shot and almost surely in its first step. Only 0.1 % of the BARK runs (of
  either rule) have `c` by SKQD's K = 5.
* *Where the time goes:*
  * Energy rule: opens the path quickly (`y` at median K = 4, `d` at 13).
  * Amplitude rule: picks up `y` early (median 12), but `d` only at a median of
    243.5. `d` couples with |H| = 1, the same as every hypercube state on the
    frontier. Even with `d` pooled, `c` has weight 1 against a frontier of
    ~200 states (median p = 0.005 at step 300).
  * Imaginary-time rule: opens the path in the fewest steps (`y` at median
    K = 3, `d` at 4) and then selects `c` with probability ≈ 1, because the
    hypercube states on the frontier sit at a penalty far above the anchor.
    It pools `c` at K = 5 in 96 % of the runs and at K = 4 in the rest, so
    never later than SKQD. The deterministic rule pools it at K = 5 as well.

## Reading the figure

* **Left: P(step selects key) against the step.** A step is one state for BARK
  and one application of U(t) with all its shots for SKQD; the hollow symbols
  are a single SKQD shot.
  * BARK lines are the mean over key-excluded runs; the band is the 10–90 %
    range over runs. A probability of exactly 0 is drawn at the bottom tick,
    labelled 0, below the dotted line.
  * The rise at the far right is the end of the key-excluded runs. There the
    frontier is nearly exhausted, so the key's share goes to 1. Few unmodified
    runs get that far without the key (see the right panel).
* **Right: fraction of runs with the key in the subspace against K/2^N.** This
  uses the same axis as the parent infidelity plots; deterministic BARK is a
  single step.

## Note on the stochastic weights

This note comes from reading `BARK.py`; it was not tested separately here.
* In `full_bark_run`, `memory` keeps each state's potential from when it was
  ranked. The sampling weight is |potential − current energy|, so a state whose
  potential was computed long ago is weighted by how far the energy has moved
  since.
* `rank_states` also produces 0/0 coefficients for some candidates. These are
  never the selected state here: no NaN reached a selection probability.

## Run

From the repository root (writes only into this folder, about 12 minutes):

```bash
PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg python couterexample/sampling_probability/sampling_probability.py
PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg python couterexample/sampling_probability/sampling_probability.py --plot-only
```

This uses the repository's `.BARK` virtualenv; the `bark-counterexample` conda
environment of the parent README is not installed on this machine.

## Files

* `sampling_probability.py` – the study and the figure
* `key_sampling_probability.png` / `.pdf` – the figure
* `results/bark_key_probability_per_step.csv` – per step and rule: mean, median
  and 10–90 % of p_t; median frontier size; estimated and observed probability
  that the key is pooled
* `results/skqd_key_probability_per_step.csv` – SKQD per-shot and per-step
  probability of the key
* `results/key_entry_dimension.csv` – the dimension at which the key (and `y`,
  `d`) entered, per run and method
* `results/summary.json` – the numbers above and the checks
