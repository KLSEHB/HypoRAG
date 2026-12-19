#!/usr/bin/env bash
#SBATCH --job-name=formal435
#SBATCH --partition=qgpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --gres=gpu:a40:1
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x-%A-%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
umask 077
stage=$1
model="$HOME/qwen38-a40-smoke.WrNFKbPW/model"
prefix=/hpcfs/fpublic/app/miniforge3/conda/envs/qwen311
rag="$HOME/.conda/envs/RAG/bin/python"
export PATH="$prefix/bin:$PATH" PYTHONPATH="$PWD:$PWD/api_pipeline"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_NO_USAGE_STATS=1
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1
if [[ "$stage" == retrieve || "$stage" == supplement-retrieve ]]; then
    exec "$rag" hpc/vgmstream_benchmark.py "$stage"
fi
export VLLM_HOST_IP=127.0.0.1
export VLLM_PORT=$((14000 + (SLURM_JOB_ID % 500) * 32))
port=$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
url="http://127.0.0.1:$port"
log="logs/vllm-$stage-$SLURM_JOB_ID.log"
vllm serve "$model" --served-model-name Qwen/Qwen3.8-27B \
  --host 127.0.0.1 --port "$port" --tensor-parallel-size 1 --dtype bfloat16 --seed 42 \
  --enforce-eager --gpu-memory-utilization 0.90 --max-model-len 65536 \
  --max-num-seqs 36 --max-num-batched-tokens 8192 --enable-chunked-prefill \
  --language-model-only --attention-backend TRITON_ATTN --generation-config vllm \
  --reasoning-parser qwen3 > "$log" 2>&1 &
server=$!
trap 'code=$?; kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true; if (( code != 0 )); then tail -n 25 "$log"; fi' EXIT
deadline=$((SECONDS+1200))
until curl -fsS -o /dev/null --max-time 3 "$url/health" 2>/dev/null; do
  kill -0 "$server"
  if (( SECONDS >= deadline )); then echo "vLLM health timeout"; exit 1; fi
  sleep 5
done
echo "VLLM_HEALTH_OK $stage"
"$rag" hpc/vgmstream_benchmark.py "$stage" "$url/v1" "$model"
