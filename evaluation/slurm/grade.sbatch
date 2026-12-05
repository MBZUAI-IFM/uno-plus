#!/usr/bin/env bash
#SBATCH --account=arch
#SBATCH --partition=main
#SBATCH --qos=arch
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=sue-grade
# No #SBATCH --output here on purpose: a relative path resolves against the submit
# directory, and slurm fails the job outright when that directory has no runs/logs.
# launch.sh passes an absolute --output; a direct sbatch gets slurm-%j.out in cwd.
# usage: sbatch evaluation/slurm/grade.sbatch RUN_DIR   (re-grade a finished run on CPU)
: "${UNO_REPO:?export UNO_REPO (see evaluation/env.sh) before sbatch}"
mkdir -p "$1/logs-regrade-$SLURM_JOB_ID"
GRADER_NUM_PROCESSES=${GRADER_NUM_PROCESSES:-32} bash $UNO_REPO/evaluation/grade.sh "$1" "$1/logs-regrade-$SLURM_JOB_ID"
