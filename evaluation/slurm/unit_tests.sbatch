#!/usr/bin/env bash
#SBATCH --account=arch
#SBATCH --partition=main
#SBATCH --qos=arch
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=sue-unit
# No #SBATCH --output here on purpose: a relative path resolves against the submit
# directory, and slurm fails the job outright when that directory has no runs/logs.
# launch.sh passes an absolute --output; a direct sbatch gets slurm-%j.out in cwd.
: "${UNO_REPO:?export UNO_REPO (see evaluation/env.sh) before sbatch}"
export PATH=${EVAL_ENV_BIN:-$(dirname $(command -v python3))}:$PATH   # copy of the conda env sglang-uno
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
cd $UNO_REPO
python -m unittest discover -s tests -t . -v 2>&1 | tail -40
