#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo_dir"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}

if [ -z "${HERASYS_PYTHON:-}" ]; then
  if [ -x "$repo_dir/.venv/bin/python" ]; then
    HERASYS_PYTHON="$repo_dir/.venv/bin/python"
  else
    HERASYS_PYTHON=$(command -v python3)
  fi
fi
if [ -z "${HERASYS_RAY:-}" ]; then
  if [ -x "$(dirname "$HERASYS_PYTHON")/ray" ]; then
    HERASYS_RAY="$(dirname "$HERASYS_PYTHON")/ray"
  else
    HERASYS_RAY=$(command -v ray)
  fi
fi

export HERASYS_PYTHON HERASYS_RAY
export HERASYS_PG_DSN=${HERASYS_PG_DSN:-"host=127.0.0.1 port=15432 dbname=postgres user=$(id -un)"}
export RAY_TMPDIR="$repo_dir/.runtime/ray_resident"
PORT=${HERASYS_RAY_PORT:-6399}
mkdir -p "$RAY_TMPDIR"

LLM_MODEL=${HERASYS_LLM_MODEL:-${MODEL_DIR:+${MODEL_DIR}/Meta-Llama-3-8B}}
LLM_MODEL=${LLM_MODEL:-meta-llama/Meta-Llama-3-8B}
EMBEDDING_MODEL=${HERASYS_EMBEDDING_MODEL:-${MODEL_DIR:+${MODEL_DIR}/bge-large-en-v1.5}}
EMBEDDING_MODEL=${EMBEDDING_MODEL:-BAAI/bge-large-en-v1.5}
RERANKER_MODEL=${HERASYS_RERANKER_MODEL:-${MODEL_DIR:+${MODEL_DIR}/bge-reranker-large}}
RERANKER_MODEL=${RERANKER_MODEL:-BAAI/bge-reranker-large}

cmd=${1:-start}
case "$cmd" in
  stop)
    "$HERASYS_RAY" stop --force || true
    rm -f .runtime/resident_cluster.json
    ;;
  status)
    cat .runtime/resident_cluster.json 2>/dev/null || echo "Not running"
    nvidia-smi
    ;;
  start)
    "$HERASYS_RAY" stop --force >/dev/null 2>&1 || true
    "$HERASYS_RAY" start --head --node-ip-address=127.0.0.1 --port="$PORT" \
      --num-cpus=32 --num-gpus=2 --include-dashboard=false \
      --temp-dir="$RAY_TMPDIR"
    "$HERASYS_PYTHON" -m HeraSys.resident \
      --address="127.0.0.1:$PORT" \
      --llm-model "$LLM_MODEL" \
      --embedding-model "$EMBEDDING_MODEL" \
      --reranker-model "$RERANKER_MODEL" \
      --llm-instances 2 --model-instances 3 --rerank-instances 4 --vector-instances 3 \
      --vector-backend pgvector \
      --gpu-memory-utilization 0.78 --max-model-len 2048 \
      --max-batch-size 32 --prefill-token-budget 4096 \
      --reranker-dtype float32 --reranker-max-length 128 \
      --reranker-on-cpu --rerank-cpu-threads 24 \
      --llm-gpu-share 0.76 --aux-gpu-share 0.06
    nvidia-smi
    ;;
  *)
    echo "Usage: $0 {start|stop|status}" >&2
    exit 2
    ;;
esac
