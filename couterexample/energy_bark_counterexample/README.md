# Sparse energy-BARK counterexample

This folder contains the Hamiltonian and experiment source extracted from
`energy_bark_counterexample_reimplementation.zip`. The scripts do not read the
archive, so it can be removed after extraction.

For the 10-qubit embedding (`m=9`), regenerate the trajectories with the
repository's `SKQD.full_skqd_run`, `BARK.full_bark_run` (energy selection),
`BARK.simplified_bark_run` (amplitude selection) and
`BARK.imaginary_time_bark_run` (imaginary-time selection, tau = 0.3), together
with the stochastic version of all three (`BARK(..., stochastic=True)`, 50 seeds
each), then create the PaperFigures-style infidelity plot (PNG and PDF):

```bash
MPLCONFIGDIR=/tmp/mplconfig MPLBACKEND=Agg conda run -n bark-counterexample python couterexample/energy_bark_counterexample/repo_implementation_comparison.py
MPLCONFIGDIR=/tmp/mplconfig MPLBACKEND=Agg conda run -n bark-counterexample python couterexample/energy_bark_counterexample/plot_infidelity.py
```

The plot compares SKQD, energy-BARK, amplitude-BARK, imaginary-time BARK and
their stochastic versions, the latter as the median over seeds with the band of
`PaperFigures.BAND_QUANTILES`. Its x-coordinate is the subspace dimension
divided by the full 10-qubit dimension, `K/2^10`, on a log axis. The
Hamiltonian builder and archive's original standalone runner are also retained
here; the repo-based comparison does not depend on the zip archive.
