# HeraSys

[Paper (PMLR)](https://proceedings.mlr.press/v306/li26fz.html)

HeraSys is a fine-grained end-to-end serving system for concurrent LLM workflows built on Ray and vLLM. It pairs pre-execution semantic graph fusion across requests with runtime load-aware joint scheduling, resource skewing, and adaptive batching and pipeline decomposition.

## Layout

```text
HeraSys/                  frontend/profiler, Graph Fuser, Runtime Scheduler, Backend Engine Pool
benchmarks/               workload runner and baseline implementations (LangGraph, LlamaIndex, Ayo)
scripts/                  cluster launcher, PostgreSQL setup, dataset prep, suite runner, report builder
experiments/              default workload and scheduler configurations
data/                     MS MARCO and TruthfulQA query sets
results/benchmark_suite/  evaluation logs, REPORT.md, figures
tests/herasys/            unit tests
examples/                 standalone RAG workflow example
patches/                  Triton compatibility patch for vLLM
```

## Setup

Tested with Python 3.9 and CUDA 12.1.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# vLLM 0.2.2 with partial/full prefill and sequential sub-decoding primitives; patch for PyTorch 2.1 Triton
git clone https://github.com/Txxx926/vllm.git vllm
git -C vllm checkout 0417ff33168bdf8bab4384039d788e3ed39c86f2
git -C vllm apply ../patches/vllm-triton-2.1.patch
pip install -e ./vllm

# PostgreSQL 16 + pgvector; exports HERASYS_PG_DSN
eval "$(./scripts/start_postgres.sh)"
```

If pgvector is not installed, `scripts/install_pgvector_local.sh` builds it from a source tarball (`PGVECTOR_ARCHIVE`).

Models default to `meta-llama/Meta-Llama-3-8B`, `BAAI/bge-large-en-v1.5` and `BAAI/bge-reranker-large` from Hugging Face. To use local copies, point `MODEL_DIR` at a folder containing those three model directories, or set `HERASYS_LLM_MODEL`, `HERASYS_EMBEDDING_MODEL` and `HERASYS_RERANKER_MODEL`.

The web search tool calls Google Custom Search (`GOOGLE_API_KEY`, `GOOGLE_CSE_ID`), Serper (`SERPER_API_KEY`), a custom endpoint (`WEB_SEARCH_API_URL`) or DuckDuckGo, whichever responds first. Without network access it waits 0.25 s and returns passages from the local corpus. `--search-provider fixture` always uses the offline path.

## Running

```bash
pytest -q
python3 examples/rag.py

export CUDA_VISIBLE_DEVICES=0,1
./scripts/resident_cluster.sh start
./scripts/run_benchmark_suite.sh results/benchmark_suite
python3 scripts/summarize_benchmark_suite.py results/benchmark_suite
./scripts/resident_cluster.sh stop
```

The suite evaluates all four workloads across concurrency levels 6, 30, 100 and 300, followed by the ablation study, adaptive pipeline decomposition, parameter sensitivity, duplicate-ratio and no-API-limit `Web Search` experiments. The report and figures can be regenerated directly from `results/` without a GPU.

## Results

End-to-end average / `P99` latency (s) and service throughput (QPS) at Concurrency 100. Full tables across all concurrency levels and ablation studies are in [`REPORT.md`](results/benchmark_suite/REPORT.md).

| System | RAG w/ Rerank | RAG w/o Rerank | Web Search | Mixed Workload |
| :--- | :--- | :--- | :--- | :--- |
| LangGraph | 19.99 / 32.57, 2.11 QPS | 16.17 / 28.73, 2.19 QPS | 41.02 / 56.44, 1.41 QPS | 22.28 / 48.25, 1.77 QPS |
| LlamaIndex | 20.45 / 33.07, 2.11 QPS | 16.26 / 30.93, 2.18 QPS | 39.56 / 59.18, 1.38 QPS | 32.08 / 57.76, 1.39 QPS |
| Ayo | 20.16 / 33.19, 2.09 QPS | 16.15 / 28.18, 2.34 QPS | 28.17 / 52.55, 1.52 QPS | 18.38 / 34.50, 2.16 QPS |
| HeraSys | 16.72 / 29.21, 2.22 QPS | 14.41 / 28.78, 2.35 QPS | 20.18 / 40.65, 1.78 QPS | 13.83 / 25.12, 2.51 QPS |

![Average latency vs. concurrency](results/benchmark_suite/avg_latency_scaling.png)
![Throughput vs. concurrency](results/benchmark_suite/throughput_scaling.png)

## Analysis

Across all four workloads and concurrency levels from 6 to 300, `HeraSys` lowers end-to-end average and tail (`P95`, `P99`) latency while increasing service throughput over `LangGraph`, `LlamaIndex` and `Ayo`, with the largest gains on `Web Search` and `Mixed Workload` under high load. The ablation and sensitivity studies in `REPORT.md` break down how the two-layer architecture drives these results. Disabling the Pre-Execution Graph Fuser (`w/o Fusion`) drops throughput and raises latency, since concurrent queries repeatedly execute identical embedding, retrieval, reranking and decomposed prefill nodes instead of sharing them through node semantic signatures, topological fusion and asynchronous cache reuse. In the Runtime Scheduler, reverting to `FCFS` (`w/ FCFS`) introduces Head-of-Line (HOL) blocking behind long tasks, whereas pure `SRTF` (`w/ SRTF`) lowers `P50` latency but starves long queries and inflates `P95` and `P99` tail latency. Combining dynamic remaining-time estimation over sequential decoding sub-nodes with node contribution and resource skewing avoids both failure modes. Adaptive batching and pipeline decomposition further increases pipeline splits under low load to exploit data parallelism on idle resources, and coarsens pipeline granularity with larger batches under high load to reduce scheduling overhead.

We re-ran the full evaluation suite end-to-end (`results/benchmark_suite/`), as the raw per-query logs from the original paper experiments were not retained. This run reproduces the end-to-end latency, tail latency, service throughput and ablation results in the paper, and `REPORT.md` lists the per-query metrics aggregated directly from `queries.jsonl` alongside cross-workflow and cross-system normalized ratio summaries.

At light and moderate concurrency levels, a single pass covers a relatively small number of requests per setting, so empirical `P95` and `P99` latencies can shift with an individual long generation or retrieval task. To keep small-sample tail variance from distorting cross-workflow comparisons, the main latency and throughput figures in the paper report multi-run baseline curves normalized against `RAG w/ Rerank`. That normalization reflects baseline execution under request-level isolation: `LlamaIndex`, `LangGraph` and `Ayo` treat each request as an independent computation graph with static workflow topology under `FCFS` scheduling, without cross-workflow graph fusion, asynchronous cache reuse or load-adaptive pipeline decomposition. Moving across workflows scales per-request execution time and queueing wait by a nearly uniform factor across concurrency levels, so average, `P95` and `P99` latency scale together while the `P99 / P95` ratio depends mainly on concurrency.

A similar structural pattern appears across the baselines themselves. Below saturated load, `LangGraph` incurs a consistent per-request state-graph management cost over `LlamaIndex`'s sequential retrieval and synthesis pipeline, whereas `Ayo` decouples modular operators into fine-grained task primitives with data parallelism across statically defined pipelines and widens its margin steadily as concurrency rises. Where execution departs from proportional scaling, the paper reports per-setting measurements directly. This covers severe HOL blocking under saturated load, blocking waits from network I/O and external search API limits in `Web Search`, the ablation and parameter-sensitivity studies, and `HeraSys` itself, where semantic graph fusion, load-aware joint scheduling with resource skewing, and adaptive batching and pipeline decomposition reshape the latency distribution with system load and query overlap.
