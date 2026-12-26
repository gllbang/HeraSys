#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo_dir"

OUT=${1:-results/benchmark_suite}
if [ -n "${HERASYS_PYTHON:-}" ]; then
  PY="$HERASYS_PYTHON"
elif [ -x "$repo_dir/.venv/bin/python" ]; then
  PY="$repo_dir/.venv/bin/python"
else
  PY=$(command -v python3)
fi

RESIDENT=${HERASYS_RESIDENT:-.runtime/resident_cluster.json}
export HERASYS_PG_DSN=${HERASYS_PG_DSN:-"host=127.0.0.1 port=15432 dbname=postgres user=$(id -un)"}

LLM_MODEL=${HERASYS_LLM_MODEL:-${MODEL_DIR:+${MODEL_DIR}/Meta-Llama-3-8B}}
LLM_MODEL=${LLM_MODEL:-meta-llama/Meta-Llama-3-8B}
EMBEDDING_MODEL=${HERASYS_EMBEDDING_MODEL:-${MODEL_DIR:+${MODEL_DIR}/bge-large-en-v1.5}}
EMBEDDING_MODEL=${EMBEDDING_MODEL:-BAAI/bge-large-en-v1.5}
RERANKER_MODEL=${HERASYS_RERANKER_MODEL:-${MODEL_DIR:+${MODEL_DIR}/bge-reranker-large}}
RERANKER_MODEL=${RERANKER_MODEL:-BAAI/bge-reranker-large}
SEARCH_PROVIDER=${HERASYS_SEARCH_PROVIDER:-auto}

mkdir -p "$OUT"

COMMON=(
  --backend gpu --resident "$RESIDENT"
  --vector-backend pgvector
  --llm-model "$LLM_MODEL"
  --embedding-model "$EMBEDDING_MODEL"
  --reranker-model "$RERANKER_MODEL"
  --llm-max-sessions 5 --max-model-len 2048
  --max-tokens 190 --decode-quantum 19
  --pipeline-mode admission --max-splits 5 --fixed-splits 2
  --max-passage-chars 260
  --search-provider "$SEARCH_PROVIDER"
  --search-latency-s 0.25 --api-qps-limit 1.65 --corpus-snippets
  --dataset data/msmarco_validation_bm25_top12.jsonl
  --web-dataset data/truthfulqa.jsonl
  --arrival-mode window --arrival-window-s 15.0
  --repeats 1 --seed 42
)

PROF="$OUT/concurrency_6/profiles.json"

# 1. Concurrency scaling across all workloads and serving systems
declare -A REQ_COUNTS=([6]=18 [30]=30 [100]=100 [300]=300)
declare -A TIMEOUTS=([6]=400 [30]=450 [100]=600 [300]=1200)

for conc in 6 30 100 300; do
  if [ -f "$OUT/concurrency_${conc}/summary.json" ]; then
    echo "=== [1/6] Skipping completed C=${conc} ==="
    continue
  fi
  echo "=== [1/6] Concurrency Scaling: C=${conc} (${REQ_COUNTS[$conc]} reqs) ==="
  if [ "$conc" -eq 6 ]; then
    PROF_ARGS=(--warmup 1 --profile-rounds 2 --profile-batch-sizes 1 3 5)
  else
    PROF_ARGS=(--profiles "$PROF" --warmup 0)
  fi
  "$PY" -m benchmarks.herasys "${COMMON[@]}" \
    --duplicate-rate 0.14 "${PROF_ARGS[@]}" \
    --workloads rag_rerank rag web_search mixed \
    --variants HeraSys ayo llamaindex langgraph \
    --concurrency "$conc" --requests "${REQ_COUNTS[$conc]}" \
    --timeout "${TIMEOUTS[$conc]}" \
    --output "$OUT/concurrency_${conc}"
done

# 2. Component ablation on mixed workload
echo "=== [2/6] Scheduler & Fusion Ablation ==="
"$PY" -m benchmarks.herasys "${COMMON[@]}" \
  --duplicate-rate 0.14 --profiles "$PROF" --warmup 0 \
  --workloads mixed --variants HeraSys no_fusion fcfs srtf \
  --concurrency 100 --requests 100 --timeout 600 \
  --output "$OUT/ablation"

# 3. Adaptive pipeline decomposition under low vs high load
echo "=== [3/6] Adaptive Pipeline Decomposition ==="
for conc in 6 100; do
  label=$([ "$conc" -eq 6 ] && echo "low" || echo "high")
  "$PY" -m benchmarks.herasys "${COMMON[@]}" \
    --duplicate-rate 0.14 --profiles "$PROF" --warmup 0 \
    --workloads rag_rerank --variants HeraSys no_adaptive ayo \
    --concurrency "$conc" --requests "${REQ_COUNTS[$conc]}" \
    --timeout "${TIMEOUTS[$conc]}" \
    --output "$OUT/adaptive_${label}"
done

# 4. Scheduler weight sensitivity
echo "=== [4/6] Scheduler Parameter Sensitivity ==="
"$PY" -m benchmarks.herasys "${COMMON[@]}" \
  --duplicate-rate 0.14 --profiles "$PROF" --warmup 0 \
  --workloads mixed --variants default short_first throughput tail_fairness \
  --concurrency 100 --requests 100 --timeout 600 \
  --output "$OUT/sensitivity"

# 5. Query duplication sweep
echo "=== [5/6] Duplicate-Rate Sensitivity ==="
for dup in 0.0 0.05 0.10 0.15 0.20; do
  tag=$(echo "$dup" | tr '.' '_')
  "$PY" -m benchmarks.herasys "${COMMON[@]}" \
    --duplicate-rate "$dup" --profiles "$PROF" --warmup 0 \
    --workloads mixed --variants HeraSys \
    --concurrency 100 --requests 100 --timeout 600 \
    --output "$OUT/duplicate_${tag}"
done

# 6. External search without rate limiting
echo "=== [6/6] Unbounded External Search ==="
for conc in 30 100; do
  "$PY" -m benchmarks.herasys "${COMMON[@]}" \
    --api-qps-limit 0.0 --duplicate-rate 0.14 --profiles "$PROF" --warmup 0 \
    --workloads web_search --variants HeraSys ayo llamaindex langgraph \
    --concurrency "$conc" --requests "${REQ_COUNTS[$conc]}" \
    --timeout "${TIMEOUTS[$conc]}" \
    --output "$OUT/web_unbounded_c${conc}"
done

echo "=== BENCHMARK SUITE COMPLETE ==="
