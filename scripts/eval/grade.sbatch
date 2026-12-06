#!/usr/bin/env bash
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=sue-grade
# No #SBATCH --output here on purpose: a relative path resolves against the submit
# directory, and slurm fails the job outright when that directory has no runs/logs.
# launch.sh passes an absolute --output; a direct sbatch gets slurm-%j.out in cwd.
# Re-grade a run on CPU:  scripts/<model>/eval.sh grade RUN [--partial]
# (or directly: sbatch scripts/eval/grade.sbatch RUN_DIR [--partial])
: "${UNO_REPO:?export UNO_REPO (see scripts/eval/env.sh) before sbatch}"
RUN_DIR=$1; shift
mkdir -p "$RUN_DIR/logs-regrade-$SLURM_JOB_ID"
GRADER_NUM_PROCESSES=${GRADER_NUM_PROCESSES:-32} bash $UNO_REPO/scripts/eval/grade.sh "$@" "$RUN_DIR" "$RUN_DIR/logs-regrade-$SLURM_JOB_ID"
