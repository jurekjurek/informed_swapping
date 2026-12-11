#!/bin/bash
#SBATCH --job-name=paper_figures
#SBATCH --partition=intelsr_long
#SBATCH --time=01:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/paper_figures_%j.log
module load Python/3.10.4-GCCcore-11.3.0
source /home/erosanow_hpc/informed_swapping/.SKQD/bin/activate
# Redraws the paper figures of a merged study; submit_bitstrings.sh already
# does this at the end of its merge job. Defaults: study v6 (imaginary-time BARK
# against SKQD, machine-independent). For v5: DATA=equal_bitstrings_heisenberg_results_v5.csv
# OUTPUT=PaperFigures_v5. For v4: DATA=equal_bitstrings_heisenberg_results_balanced_runs.csv
# OUTPUT=equal_bitstrings_plots_heisenberg_balanced_runs/PaperFigures sbatch submit_paper_figures.sh
DATA=${DATA:-equal_bitstrings_heisenberg_results_v6.csv}
OUTPUT=${OUTPUT:-PaperFigures_v6}
python PaperFigures.py --data "$DATA" --output "$OUTPUT"
