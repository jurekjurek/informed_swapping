#!/bin/bash
# ---------------------------------------------------------------------------
# SLURM submit script for EqualNumberOfBitstrings.py
#
# Same shape as submit_study.sh: run it directly and it submits itself as a job
# array plus a dependent merge job, which also draws the figures. Run it under
# SLURM (which is what the submission does) and it executes one array task.
# In front of the array runs a plan job, which selects the Hamiltonians of
# --balanced; that takes too long for the login node. After the merge runs a
# post job, which makes everything else the paper needs, all into PAPER_FIGURES/:
#
#   plan -> array (the shards) -> merge (CSV, Figs. 1-3 and A1-A4)
#        -> post  (Fig. A5 tau dependence, weight trace, the published package
#                  PUBLISH_DIR: its data rebuilt from the shards, its figures
#                  redrawn, the 49-qubit figure)
#
#   ./submit_bitstrings.sh                        # submit with the settings below
#   NUM_JOBS=40 ./submit_bitstrings.sh            # override any setting from the env
#   PARTITION=long TIME=48:00:00 ./submit_bitstrings.sh
#   ./submit_bitstrings.sh --plan                 # just print the split, submit nothing
#                                                 # (selects on the login node if
#                                                 # the plan job has not yet)
#
# Because every shard gets the same estimated load, one TIME and one MEM
# setting fits every shard -- that is the whole point of the cost-balanced split.
#
# To go easy on the SLURM controller, one array task does not run one shard but
# SHARDS_PER_JOB of them, side by side as background processes with CPUS cores
# each. Same cores per shard, all at once, so the wall time is unchanged -- but
# 40 shards become 5 array tasks instead of 40.
# Unlike the fixed-target study, these runs grow a pool proportional to the
# Hilbert space, so MAX_FRACTION is the knob that decides the cost: halving it
# takes roughly an order of magnitude off the largest cells.
#
# The defaults below are study v6: imaginary-time BARK against SKQD (and the
# ceiling), on exactly the Hamiltonians and initial states of v4 and v5 -- their
# selection is copied over from SELECTION_FROM -- ending in the paper figures
# in PAPER_FIGURES/. v6 differs from v5 only in being machine-independent:
# near-equal scores (within Subspace.TIE_TOLERANCE) are tied and broken by a
# fixed order, a degenerate lowest subspace eigenvalue is read out as the
# fidelity of its whole eigenspace, and every SKQD run has its own seed. v5 was
# SHARD_DIR=bitstring_shards_heisenberg_v5, OUTPUT=..._results_v5.csv,
# OUTPUT_ROOT=..._plots_heisenberg_v5. v4 was the same study with
# BARK_VARIANTS="full simplified", SHARD_DIR=bitstring_shards_heisenberg_balanced_runs,
# OUTPUT=equal_bitstrings_heisenberg_results_balanced_runs.csv and
# OUTPUT_ROOT=equal_bitstrings_plots_heisenberg_balanced_runs.
# ---------------------------------------------------------------------------
#SBATCH --job-name=debunk-sqkd-bits
#SBATCH --ntasks=1
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

module load Python/3.10.4-GCCcore-11.3.0 && source /home/erosanow_hpc/informed_swapping/.SKQD/bin/activate

# ----------------------------- configuration -------------------------------
NUM_HAMILTONIANS=${NUM_HAMILTONIANS:-20}
NUM_SITES=${NUM_SITES:-"6 8 10 12"}
DIMENSIONS=${DIMENSIONS:-"1 2"}               # 1 = chain, 2 = open rectangle
DELTAS=${DELTAS:-"0 0.5 1 2 5 10"}            # XXZ anisotropies
DISTANCES=${DISTANCES:-"1 2 3"}               # largest bond distances; 1 = nearest neighbours
NUM_INITIAL_STATES=${NUM_INITIAL_STATES:-6}   # from each end of the overlap distribution
N_REPEATS=${N_REPEATS:-3}                     # SKQD trajectories per run
BARK_VARIANTS=${BARK_VARIANTS:-"imaginary-time"}  # any of: full simplified imaginary-time
GRID_POINTS=${GRID_POINTS:-30}                # budgets at which the curves are read
MAX_FRACTION=${MAX_FRACTION:-0.5}             # largest budget, as a fraction of 2^N
NUM_JOBS=${NUM_JOBS:-40}                      # shards the study is split into
SHARDS_PER_JOB=${SHARDS_PER_JOB:-8}           # shards run side by side in one array task

PARTITION=${PARTITION:-intelsr_long}                 # empty -> cluster default
TIME=${TIME:-07-00:00:00}
MEM=${MEM:-40G}                          # per shard, in G; a task asks for SHARDS_PER_JOB times this
# As in the other study: a very large number of small-to-medium dense LAPACK
# calls plus single-threaded sampling, not a few big ones. Few threads per task,
# spend the freed cores on more shards instead.
CPUS=${CPUS:-4}                          # per shard; a task asks for SHARDS_PER_JOB times this
THROTTLE=${THROTTLE:-}                   # e.g. 2 -> at most 2 array tasks at once
PLAN_CPUS=${PLAN_CPUS:-16}               # the plan job selects one group per core
PLAN_TIME=${PLAN_TIME:-02:00:00}
POST_CPUS=${POST_CPUS:-16}               # TauDependence re-runs 80 IT-BARK runs (~25 s each), one per core
POST_TIME=${POST_TIME:-06:00:00}
POST_MEM=${POST_MEM:-32G}

BALANCE=${BALANCE:-cost}                 # cost (load-balanced) or stratified
DENSE_LIMIT=${DENSE_LIMIT:-4096}         # dimension up to which SKQD gets the
                                         # full eigendecomposition; 0 disables
SHARD_DIR=${SHARD_DIR:-bitstring_shards_heisenberg_v6}
OUTPUT=${OUTPUT:-equal_bitstrings_heisenberg_results_v6.csv}
OUTPUT_ROOT=${OUTPUT_ROOT:-equal_bitstrings_plots_heisenberg_v6}
PAPER_FIGURES=${PAPER_FIGURES:-PaperFigures_v6}  # where PaperFigures.py writes; empty -> skip
# Shard folder of an earlier study whose selection of Hamiltonians and initial
# states (balanced_runs.csv) is copied into SHARD_DIR before planning, so that
# both studies run the very same cells. Empty, or no table there -> select anew.
SELECTION_FROM=${SELECTION_FROM:-bitstring_shards_heisenberg_v5}
# The published code and data (README there); the post job rebuilds its
# data/heisenberg_results.csv.gz from the shards and redraws its figures/.
# Empty -> skip.
PUBLISH_DIR=${PUBLISH_DIR:-CodeToPublish}
PYTHON=${PYTHON:-python}
EXTRA_ARGS=${EXTRA_ARGS:-}               # e.g. "--overwrite" or "--no-resume"
# ---------------------------------------------------------------------------

STUDY_ARGS=(
  --num-hamiltonians "$NUM_HAMILTONIANS"
  --num-sites $NUM_SITES
  --dimensions $DIMENSIONS
  --deltas $DELTAS
  --distances $DISTANCES
  --num-initial-states "$NUM_INITIAL_STATES"
  --n-repeats "$N_REPEATS"
  --bark-variants $BARK_VARIANTS
  --grid-points "$GRID_POINTS"
  --max-fraction "$MAX_FRACTION"
  --num-jobs "$NUM_JOBS"
  --shard-dir "$SHARD_DIR"
  --balance "$BALANCE"
  --dense-limit "$DENSE_LIMIT"
  --balanced
)

# ------------------------------ worker mode --------------------------------
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  cd "${SLURM_SUBMIT_DIR:-$PWD}"
  # CPUS threads per shard, so the shards of this task share its cores evenly
  # instead of every BLAS grabbing all of them.
  export OMP_NUM_THREADS="$CPUS"
  export MKL_NUM_THREADS="$OMP_NUM_THREADS"
  export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"

  first=$((SLURM_ARRAY_TASK_ID * SHARDS_PER_JOB))
  last=$((first + SHARDS_PER_JOB - 1))
  (( last > NUM_JOBS - 1 )) && last=$((NUM_JOBS - 1))
  echo "host=$(hostname) task=$SLURM_ARRAY_TASK_ID shards=$first-$last threads/shard=$OMP_NUM_THREADS"

  # Plain background processes, not srun steps: nothing here reaches the
  # controller. Each shard logs to a file of its own.
  pids=()
  for (( shard = first; shard <= last; shard++ )); do
    "$PYTHON" EqualNumberOfBitstrings.py run "${STUDY_ARGS[@]}" \
        --job-index "$shard" $EXTRA_ARGS \
        > "logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_shard${shard}.out" \
        2> "logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_shard${shard}.err" &
    pids+=("$!")
  done

  # Wait for every shard; fail the task if any of them failed, so the
  # afterok merge still never runs on incomplete results.
  failed=0
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      echo "shard $((first + i)) failed" >&2
      failed=1
    fi
  done
  exit "$failed"
fi

# ------------------------------- post mode ---------------------------------
# After the merge: the figures that re-run IT-BARK themselves, and the published
# package. Every figure of the paper then is in PAPER_FIGURES/.
if [[ "${1:-}" == "--post" ]]; then
  cd "${SLURM_SUBMIT_DIR:-$PWD}"
  set -x
  "$PYTHON" TauDependence.py --shards "$SHARD_DIR" --output "$PAPER_FIGURES"
  "$PYTHON" WeightTrace.py --shards "$SHARD_DIR" --output "$PAPER_FIGURES"
  if [[ -n "$PUBLISH_DIR" ]]; then
    "$PYTHON" ExportPublishedData.py "$SHARD_DIR" "$PUBLISH_DIR/data/heisenberg_results.csv.gz"
    (cd "$PUBLISH_DIR" && "$PYTHON" make_figures.py && "$PYTHON" guided_sparse_49q.py)
    cp "$PUBLISH_DIR/figures/bark_vs_skqd_energy_error.pdf" "$PAPER_FIGURES/"
  fi
  exit 0
fi

# ---------------------------- submission mode ------------------------------
SCRIPT="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"

# Take over the selection of an earlier study, unless this one has its own.
mkdir -p "$SHARD_DIR"
if [[ -n "$SELECTION_FROM" && ! -e "$SHARD_DIR/balanced_runs.csv" ]]; then
  if [[ -e "$SELECTION_FROM/balanced_runs.csv" ]]; then
    cp "$SELECTION_FROM/balanced_runs.csv" "$SHARD_DIR/balanced_runs.csv"
    echo "copied the selection of $SELECTION_FROM into $SHARD_DIR"
  else
    echo "WARNING: no $SELECTION_FROM/balanced_runs.csv; the plan job selects anew" >&2
  fi
fi

# Show the split and stop, if asked.
if [[ "${1:-}" == "--plan" ]]; then
  exec "$PYTHON" EqualNumberOfBitstrings.py plan "${STUDY_ARGS[@]}"
fi

mkdir -p logs "$SHARD_DIR"

# Plan in a job of its own rather than here on the login node: with --balanced
# it first selects the Hamiltonians, into $SHARD_DIR where every array task
# reads them, and that takes too long here. The split goes to its log. Once the
# selection is on disk, a resubmission just reads it back.
PLAN_JOB=$(sbatch --parsable \
  --job-name=debunk-sqkd-bits-plan \
  --time="$PLAN_TIME" --mem=16G --cpus-per-task="$PLAN_CPUS" \
  ${PARTITION:+--partition="$PARTITION"} \
  --output="logs/plan_%j.out" --error="logs/plan_%j.err" \
  --wrap="cd '$PWD' && $PYTHON EqualNumberOfBitstrings.py plan ${STUDY_ARGS[*]}")
echo "submitted plan job $PLAN_JOB (split in logs/plan_$PLAN_JOB.out)"

NUM_TASKS=$(( (NUM_JOBS + SHARDS_PER_JOB - 1) / SHARDS_PER_JOB ))
ARRAY_SPEC="0-$((NUM_TASKS - 1))"
[[ -n "$THROTTLE" ]] && ARRAY_SPEC="${ARRAY_SPEC}%${THROTTLE}"

[[ "$MEM" =~ ^([0-9]+)[Gg]$ ]] || { echo "MEM must be given in G, e.g. 40G" >&2; exit 1; }
TASK_MEM="$(( BASH_REMATCH[1] * SHARDS_PER_JOB ))G"
TASK_CPUS=$(( CPUS * SHARDS_PER_JOB ))

SBATCH_COMMON=(--time="$TIME" --mem="$TASK_MEM" --cpus-per-task="$TASK_CPUS")
[[ -n "$PARTITION" ]] && SBATCH_COMMON+=(--partition="$PARTITION")

ARRAY_JOB=$(sbatch --parsable --dependency="afterok:${PLAN_JOB}" --array="$ARRAY_SPEC" \
  "${SBATCH_COMMON[@]}" "$SCRIPT")
echo "submitted array job $ARRAY_JOB ($ARRAY_SPEC: $NUM_JOBS shards, $SHARDS_PER_JOB per task,"
echo "  $TASK_CPUS cores / $TASK_MEM each; runs after the plan job succeeds)"

# Merge once every task has succeeded, then draw the figures from the merged
# CSV: the paper figures first, since they are what the study is for, then the
# per-cluster figures. afterok means a failed task blocks all of it, so partial
# results are never silently written out -- or plotted -- as if complete.
PAPER_STEP=""
[[ -n "$PAPER_FIGURES" ]] && PAPER_STEP="$PYTHON PaperFigures.py --data '$OUTPUT' --output '$PAPER_FIGURES' && "
MERGE_JOB=$(sbatch --parsable \
  --dependency="afterok:${ARRAY_JOB}" \
  --job-name=debunk-sqkd-bits-merge \
  --time=04:00:00 --mem=8G --cpus-per-task=1 \
  ${PARTITION:+--partition="$PARTITION"} \
  --output="logs/merge_%j.out" --error="logs/merge_%j.err" \
  --wrap="cd '$PWD' && $PYTHON EqualNumberOfBitstrings.py merge ${STUDY_ARGS[*]} --output '$OUTPUT' && ${PAPER_STEP}$PYTHON EqualNumberOfBitstrings.py plot ${STUDY_ARGS[*]} --output '$OUTPUT' --output-root '$OUTPUT_ROOT'")
echo "submitted merge job $MERGE_JOB (runs after the array succeeds)"

JOBS="$PLAN_JOB,$ARRAY_JOB,$MERGE_JOB"
if [[ -n "$PAPER_FIGURES" ]]; then
  POST_JOB=$(sbatch --parsable \
    --dependency="afterok:${MERGE_JOB}" \
    --job-name=debunk-sqkd-bits-post \
    --time="$POST_TIME" --mem="$POST_MEM" --cpus-per-task="$POST_CPUS" \
    ${PARTITION:+--partition="$PARTITION"} \
    --output="logs/post_%j.out" --error="logs/post_%j.err" \
    "$SCRIPT" --post)
  echo "submitted post job $POST_JOB (Fig. A5, weight trace, ${PUBLISH_DIR:-no} published package;"
  echo "  runs after the merge succeeds)"
  JOBS="$JOBS,$POST_JOB"
fi
echo
echo "watch:   squeue -j $JOBS"
echo "logs:    logs/"
echo "result:  $OUTPUT"
echo "figures: $OUTPUT_ROOT/"
[[ -n "$PAPER_FIGURES" ]] && echo "paper:   $PAPER_FIGURES/   (every figure of the paper, once the post job is done)"
[[ -n "$PAPER_FIGURES" && -n "$PUBLISH_DIR" ]] && echo "publish: $PUBLISH_DIR/data, $PUBLISH_DIR/figures"
echo
echo "If some tasks time out, raise TIME (or lower MAX_FRACTION) and re-run"
echo "./submit_bitstrings.sh -- finished shards in $SHARD_DIR are skipped, and a"
echo "task that died mid-shard resumes from its .partial file, so only the"
echo "missing cells are redone."
