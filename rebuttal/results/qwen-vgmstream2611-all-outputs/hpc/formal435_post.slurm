#!/usr/bin/env bash
#SBATCH --partition=qfree
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
umask 077
export PYTHONPATH="$PWD:$PWD/api_pipeline" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1
case "$1" in
  select|freeze-kb|lock|report) exec "$HOME/.conda/envs/RAG/bin/python" -m api_pipeline.formal435 "$1" ;;
  *) exit 2 ;;
esac
