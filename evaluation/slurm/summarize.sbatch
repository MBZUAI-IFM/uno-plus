#!/usr/bin/env bash
#SBATCH --account=arch
#SBATCH --partition=main
#SBATCH --qos=arch
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=sue-summarize
# No #SBATCH --output here on purpose: a relative path resolves against the submit
# directory, and slurm fails the job outright when that directory has no runs/logs.
# launch.sh passes an absolute --output; a direct sbatch gets slurm-%j.out in cwd.
: "${UNO_REPO:?export UNO_REPO (see evaluation/env.sh) before sbatch}"
python3 $UNO_REPO/evaluation/scoring/summarize.py $UNO_EVAL_ROOT/runs "$1"
