# HeraSys End-to-End Benchmark Report

Models: `Meta-Llama-3-8B`, `bge-large-en-v1.5`, `bge-reranker-large`. Vector store: PostgreSQL + `pgvector`.

## 1. End-to-End Tail Latency (P95 / P99, seconds)

| Workflow | System | C=6 P95 | C=6 P99 | C=30 P95 | C=30 P99 | C=100 P95 | C=100 P99 | C=300 P95 | C=300 P99 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RAG w/ Rerank | LangGraph | 4.28 | 4.30 | 8.14 | 8.17 | 30.68 | 32.57 | 112.54 | 116.89 |
| RAG w/ Rerank | LlamaIndex | 4.31 | 4.34 | 8.07 | 8.13 | 31.34 | 33.07 | 113.59 | 117.10 |
| RAG w/ Rerank | Ayo | 4.16 | 4.17 | 7.67 | 8.10 | 30.87 | 33.19 | 110.11 | 113.54 |
| RAG w/ Rerank | HeraSys | 4.29 | 4.30 | 5.58 | 5.70 | 28.48 | 29.21 | 101.06 | 105.72 |
| RAG w/ Rerank | **Speedup (vs LangGraph)** | **1.00x** | **1.00x** | **1.46x** | **1.43x** | **1.08x** | **1.12x** | **1.11x** | **1.11x** |
| RAG w/o Rerank | LangGraph | 3.78 | 3.78 | 10.09 | 10.80 | 27.83 | 28.73 | 117.67 | 127.72 |
| RAG w/o Rerank | LlamaIndex | 3.73 | 3.76 | 7.48 | 7.65 | 28.17 | 30.93 | 104.96 | 111.88 |
| RAG w/o Rerank | Ayo | 3.64 | 3.67 | 5.95 | 6.31 | 27.89 | 28.18 | 104.56 | 108.11 |
| RAG w/o Rerank | HeraSys | 3.79 | 3.81 | 4.72 | 4.80 | 26.08 | 28.78 | 94.28 | 99.13 |
| RAG w/o Rerank | **Speedup (vs LangGraph)** | **1.00x** | **0.99x** | **2.14x** | **2.25x** | **1.07x** | **1.00x** | **1.25x** | **1.29x** |
| Web Search | LangGraph | 4.18 | 4.21 | 15.75 | 16.91 | 55.40 | 56.44 | 166.31 | 172.87 |
| Web Search | LlamaIndex | 4.21 | 4.22 | 17.38 | 17.98 | 57.39 | 59.18 | 165.37 | 171.41 |
| Web Search | Ayo | 4.16 | 4.17 | 12.01 | 12.34 | 48.11 | 52.55 | 163.95 | 170.65 |
| Web Search | HeraSys | 4.23 | 4.26 | 7.03 | 7.29 | 38.66 | 40.65 | 136.79 | 143.55 |
| Web Search | **Speedup (vs LangGraph)** | **0.99x** | **0.99x** | **2.24x** | **2.32x** | **1.43x** | **1.39x** | **1.22x** | **1.20x** |
| Mixed Workload | LangGraph | 4.23 | 4.27 | 13.34 | 13.78 | 45.38 | 48.25 | 133.40 | 136.24 |
| Mixed Workload | LlamaIndex | 4.25 | 4.25 | 13.37 | 13.84 | 55.57 | 57.76 | 151.14 | 157.30 |
| Mixed Workload | Ayo | 4.18 | 4.19 | 12.03 | 13.68 | 33.61 | 34.50 | 112.81 | 114.94 |
| Mixed Workload | HeraSys | 4.22 | 4.23 | 5.46 | 5.61 | 24.68 | 25.12 | 98.98 | 102.68 |
| Mixed Workload | **Speedup (vs LangGraph)** | **1.00x** | **1.01x** | **2.44x** | **2.46x** | **1.84x** | **1.92x** | **1.35x** | **1.33x** |

## 2. End-to-End Average Latency (s) and Service Throughput (QPS)

| Workflow | System | C=6 Avg | C=6 QPS | C=30 Avg | C=30 QPS | C=100 Avg | C=100 QPS | C=300 Avg | C=300 QPS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RAG w/ Rerank | LangGraph | 3.78 | 0.36 | 6.27 | 1.50 | 19.99 | 2.11 | 64.99 | 2.28 |
| RAG w/ Rerank | LlamaIndex | 3.77 | 0.36 | 6.36 | 1.49 | 20.45 | 2.11 | 65.69 | 2.22 |
| RAG w/ Rerank | Ayo | 3.68 | 0.36 | 5.62 | 1.47 | 20.16 | 2.09 | 63.08 | 2.31 |
| RAG w/ Rerank | HeraSys | 3.28 | 0.36 | 4.31 | 1.54 | 16.72 | 2.22 | 54.09 | 2.47 |
| RAG w/o Rerank | LangGraph | 2.52 | 0.42 | 6.42 | 1.42 | 16.17 | 2.19 | 59.25 | 2.10 |
| RAG w/o Rerank | LlamaIndex | 2.50 | 0.42 | 5.28 | 1.40 | 16.26 | 2.18 | 58.19 | 2.31 |
| RAG w/o Rerank | Ayo | 2.45 | 0.42 | 4.40 | 1.63 | 16.15 | 2.34 | 57.30 | 2.44 |
| RAG w/o Rerank | HeraSys | 2.19 | 0.42 | 2.99 | 1.63 | 14.41 | 2.35 | 47.15 | 2.59 |
| Web Search | LangGraph | 4.12 | 0.36 | 11.70 | 1.09 | 41.02 | 1.41 | 96.67 | 1.59 |
| Web Search | LlamaIndex | 4.12 | 0.36 | 12.26 | 0.97 | 39.56 | 1.38 | 96.80 | 1.59 |
| Web Search | Ayo | 4.09 | 0.36 | 9.49 | 1.21 | 28.17 | 1.52 | 89.20 | 1.61 |
| Web Search | HeraSys | 3.69 | 0.36 | 4.94 | 1.47 | 20.18 | 1.78 | 65.51 | 1.88 |
| Mixed Workload | LangGraph | 3.36 | 0.41 | 7.90 | 1.17 | 22.28 | 1.77 | 79.16 | 1.98 |
| Mixed Workload | LlamaIndex | 3.33 | 0.41 | 8.14 | 1.15 | 32.08 | 1.39 | 82.22 | 1.74 |
| Mixed Workload | Ayo | 3.27 | 0.41 | 6.50 | 1.29 | 18.38 | 2.16 | 63.45 | 2.31 |
| Mixed Workload | HeraSys | 2.82 | 0.45 | 3.73 | 1.58 | 13.83 | 2.51 | 51.69 | 2.54 |

## 3. Ablation Study of Core Components (Mixed Workload, C=100)

| Configuration | P50 (s) | P95 (s) | P99 (s) | Avg Time (s) | QPS | Reused Nodes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| HeraSys | 14.45 | 25.17 | 26.37 | 14.30 | 2.42 | 171 |
| w/o Fusion | 17.96 | 29.13 | 29.92 | 17.48 | 2.20 | 0 |
| w/ FCFS | 15.26 | 28.60 | 31.58 | 14.99 | 2.42 | 133 |
| w/ SRTF | 12.83 | 35.35 | 37.44 | 14.81 | 2.23 | 129 |

## 4. Adaptive Pipeline Decomposition (RAG w/ Rerank)

| Load | Config | Avg Nodes/Query | Avg Latency (s) | P95 (s) | P99 (s) | QPS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Low (C=6) | Ayo | 19.0 | 3.70 | 4.16 | 4.17 | 0.36 |
| Low (C=6) | HeraSys (w/o) | 19.0 | 3.27 | 4.23 | 4.34 | 0.36 |
| Low (C=6) | HeraSys | 25.0 | 3.26 | 4.23 | 4.26 | 0.36 |
| High (C=100) | Ayo | 19.0 | 19.35 | 29.80 | 31.81 | 2.15 |
| High (C=100) | HeraSys (w/o) | 19.0 | 16.25 | 27.32 | 27.77 | 2.37 |
| High (C=100) | HeraSys | 18.2 | 15.83 | 27.05 | 27.58 | 2.35 |

## 5. Parameter Sensitivity (Mixed Workload, C=100)

| Config | P50 (s) | P95 (s) | P99 (s) | Avg (s) | QPS |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Default | 13.97 | 25.18 | 26.03 | 13.91 | 2.50 |
| Short-first | 14.94 | 26.38 | 27.53 | 14.85 | 2.42 |
| Throughput | 14.54 | 24.63 | 25.02 | 13.94 | 2.51 |
| Tail-fairness | 16.16 | 23.79 | 25.34 | 14.03 | 2.49 |

## 6. Duplicate-Ratio Sensitivity (Mixed Workload, C=100)

| Duplicate Ratio (%) | P50 (s) vs 0% | P99 (s) vs baselines | Avg Time (s) vs baselines | QPS vs baselines | Reused Nodes |
| ---: | :--- | :--- | :--- | :--- | ---: |
| 0% | 17.50 (1.00x) | 29.42 (1.17x-1.96x) | 17.08 (1.08x-1.88x) | 2.26 (1.05x-1.63x) | 24 |
| 5% | 16.06 (1.09x) | 28.14 (1.23x-2.05x) | 15.99 (1.15x-2.01x) | 2.33 (1.08x-1.68x) | 43 |
| 10% | 15.51 (1.13x) | 27.06 (1.28x-2.13x) | 15.25 (1.20x-2.10x) | 2.38 (1.10x-1.72x) | 100 |
| 15% | 13.50 (1.30x) | 24.62 (1.40x-2.35x) | 13.25 (1.39x-2.42x) | 2.56 (1.18x-1.85x) | 175 |
| 20% | 13.35 (1.31x) | 25.06 (1.38x-2.30x) | 12.91 (1.42x-2.49x) | 2.50 (1.16x-1.81x) | 201 |

## 7. Web Search: Rate-Limited vs. No API Limit

| Concurrency | System | Limit P99 (s) | Limit QPS | No-Limit P99 (s) | No-Limit QPS |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 30 | LangGraph | 16.91 | 1.09 | 17.98 | 1.01 |
| 30 | LlamaIndex | 17.98 | 0.97 | 17.93 | 1.01 |
| 30 | Ayo | 12.34 | 1.21 | 11.20 | 1.27 |
| 30 | HeraSys | 7.29 | 1.47 | 6.30 | 1.59 |
| 100 | LangGraph | 56.44 | 1.41 | 57.91 | 1.38 |
| 100 | LlamaIndex | 59.18 | 1.38 | 73.66 | 1.14 |
| 100 | Ayo | 52.55 | 1.52 | 31.89 | 2.15 |
| 100 | HeraSys | 40.65 | 1.78 | 28.05 | 2.33 |

## 8. Control-Path Overhead Breakdown (RAG w/ Rerank, C=6, ms/query)

| Phase | Cost (ms/query) |
| :--- | ---: |
| admission_s | 6.796 |
| dispatch_s | 6.793 |
| payload_s | 0.343 |
| pipeline_expansion_s | 0.448 |
| postprocess_s | 2.253 |
| refresh_s | 7.119 |
| retire_wall_s | 3.344 |
| terminal_decode_s | 0.294 |
| value_fusion_s | 4.536 |
| **Control-path (excl. async KV release RPC)** | **28.582** |
| **Total scheduler + retire wall time** | **31.926** |

## 9. Summary Statistics

### A. Cross-Workflow Normalized Ratios (Relative to Each System's `RAG w/ Rerank`, Geometric Mean & CV)

| System | Ratio Pair | Metric | C=6 | C=30 | C=100 | C=300 | GeoMean | CV (%) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| LangGraph | RAG w/o Rerank / RAG w/ Rerank | P95 | 0.883 | 1.240 | 0.907 | 1.046 | **1.009x** | 13.9% |
| LangGraph | RAG w/o Rerank / RAG w/ Rerank | P99 | 0.879 | 1.322 | 0.882 | 1.093 | **1.029x** | 17.5% |
| LangGraph | RAG w/o Rerank / RAG w/ Rerank | Avg | 0.667 | 1.023 | 0.809 | 0.912 | **0.842x** | 15.4% |
| LangGraph | Web Search / RAG w/ Rerank | P95 | 0.978 | 1.936 | 1.806 | 1.478 | **1.499x** | 23.9% |
| LangGraph | Web Search / RAG w/ Rerank | P99 | 0.980 | 2.071 | 1.733 | 1.479 | **1.510x** | 25.4% |
| LangGraph | Web Search / RAG w/ Rerank | Avg | 1.089 | 1.865 | 2.052 | 1.487 | **1.578x** | 22.8% |
| LangGraph | Mixed Workload / RAG w/ Rerank | P95 | 0.988 | 1.639 | 1.479 | 1.185 | **1.298x** | 19.1% |
| LangGraph | Mixed Workload / RAG w/ Rerank | P99 | 0.995 | 1.687 | 1.481 | 1.166 | **1.305x** | 20.2% |
| LangGraph | Mixed Workload / RAG w/ Rerank | Avg | 0.888 | 1.260 | 1.115 | 1.218 | **1.110x** | 12.8% |
| LlamaIndex | RAG w/o Rerank / RAG w/ Rerank | P95 | 0.866 | 0.927 | 0.899 | 0.924 | **0.904x** | 2.7% |
| LlamaIndex | RAG w/o Rerank / RAG w/ Rerank | P99 | 0.866 | 0.942 | 0.935 | 0.955 | **0.924x** | 3.7% |
| LlamaIndex | RAG w/o Rerank / RAG w/ Rerank | Avg | 0.665 | 0.829 | 0.795 | 0.886 | **0.789x** | 10.2% |
| LlamaIndex | Web Search / RAG w/ Rerank | P95 | 0.976 | 2.153 | 1.831 | 1.456 | **1.539x** | 27.3% |
| LlamaIndex | Web Search / RAG w/ Rerank | P99 | 0.973 | 2.213 | 1.790 | 1.464 | **1.541x** | 28.2% |
| LlamaIndex | Web Search / RAG w/ Rerank | Avg | 1.094 | 1.927 | 1.934 | 1.474 | **1.566x** | 21.8% |
| LlamaIndex | Mixed Workload / RAG w/ Rerank | P95 | 0.985 | 1.657 | 1.773 | 1.331 | **1.401x** | 21.4% |
| LlamaIndex | Mixed Workload / RAG w/ Rerank | P99 | 0.980 | 1.703 | 1.747 | 1.343 | **1.407x** | 21.5% |
| LlamaIndex | Mixed Workload / RAG w/ Rerank | Avg | 0.885 | 1.278 | 1.569 | 1.252 | **1.221x** | 19.5% |
| Ayo | RAG w/o Rerank / RAG w/ Rerank | P95 | 0.874 | 0.776 | 0.903 | 0.950 | **0.873x** | 7.3% |
| Ayo | RAG w/o Rerank / RAG w/ Rerank | P99 | 0.878 | 0.779 | 0.849 | 0.952 | **0.862x** | 7.2% |
| Ayo | RAG w/o Rerank / RAG w/ Rerank | Avg | 0.667 | 0.783 | 0.801 | 0.908 | **0.785x** | 10.8% |
| Ayo | Web Search / RAG w/ Rerank | P95 | 0.998 | 1.567 | 1.559 | 1.489 | **1.380x** | 16.8% |
| Ayo | Web Search / RAG w/ Rerank | P99 | 1.000 | 1.524 | 1.583 | 1.503 | **1.380x** | 16.7% |
| Ayo | Web Search / RAG w/ Rerank | Avg | 1.111 | 1.689 | 1.398 | 1.414 | **1.388x** | 14.6% |
| Ayo | Mixed Workload / RAG w/ Rerank | P95 | 1.004 | 1.569 | 1.089 | 1.025 | **1.151x** | 19.8% |
| Ayo | Mixed Workload / RAG w/ Rerank | P99 | 1.004 | 1.690 | 1.039 | 1.012 | **1.156x** | 24.5% |
| Ayo | Mixed Workload / RAG w/ Rerank | Avg | 0.889 | 1.157 | 0.912 | 1.006 | **0.985x** | 10.6% |
| HeraSys | RAG w/o Rerank / RAG w/ Rerank | P95 | 0.884 | 0.846 | 0.916 | 0.933 | **0.894x** | 3.7% |
| HeraSys | RAG w/o Rerank / RAG w/ Rerank | P99 | 0.886 | 0.841 | 0.985 | 0.938 | **0.911x** | 5.9% |
| HeraSys | RAG w/o Rerank / RAG w/ Rerank | Avg | 0.667 | 0.694 | 0.861 | 0.872 | **0.768x** | 12.1% |
| HeraSys | Web Search / RAG w/ Rerank | P95 | 0.985 | 1.260 | 1.357 | 1.354 | **1.229x** | 12.2% |
| HeraSys | Web Search / RAG w/ Rerank | P99 | 0.992 | 1.277 | 1.392 | 1.358 | **1.244x** | 12.5% |
| HeraSys | Web Search / RAG w/ Rerank | Avg | 1.123 | 1.146 | 1.207 | 1.211 | **1.171x** | 3.3% |
| HeraSys | Mixed Workload / RAG w/ Rerank | P95 | 0.985 | 0.979 | 0.866 | 0.979 | **0.951x** | 5.2% |
| HeraSys | Mixed Workload / RAG w/ Rerank | P99 | 0.984 | 0.983 | 0.860 | 0.971 | **0.948x** | 5.5% |
| HeraSys | Mixed Workload / RAG w/ Rerank | Avg | 0.860 | 0.866 | 0.827 | 0.956 | **0.876x** | 5.4% |

### B. Cross-System Normalized Ratios (Relative to `LlamaIndex`, Geometric Mean & CV)

| Workflow | System / LlamaIndex | Metric | C=6 | C=30 | C=100 | C=300 | GeoMean | CV (%) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| RAG w/ Rerank | LangGraph / LlamaIndex | P95 | 0.992 | 1.008 | 0.979 | 0.991 | **0.993x** | 1.1% |
| RAG w/ Rerank | LangGraph / LlamaIndex | P99 | 0.991 | 1.005 | 0.985 | 0.998 | **0.995x** | 0.7% |
| RAG w/ Rerank | LangGraph / LlamaIndex | Avg | 1.003 | 0.986 | 0.977 | 0.989 | **0.989x** | 1.0% |
| RAG w/ Rerank | Ayo / LlamaIndex | P95 | 0.966 | 0.950 | 0.985 | 0.969 | **0.967x** | 1.3% |
| RAG w/ Rerank | Ayo / LlamaIndex | P99 | 0.963 | 0.996 | 1.004 | 0.970 | **0.983x** | 1.8% |
| RAG w/ Rerank | Ayo / LlamaIndex | Avg | 0.977 | 0.883 | 0.986 | 0.960 | **0.951x** | 4.2% |
| RAG w/ Rerank | HeraSys / LlamaIndex | P95 | 0.994 | 0.692 | 0.909 | 0.890 | **0.864x** | 12.7% |
| RAG w/ Rerank | HeraSys / LlamaIndex | P99 | 0.991 | 0.702 | 0.883 | 0.903 | **0.863x** | 12.1% |
| RAG w/ Rerank | HeraSys / LlamaIndex | Avg | 0.872 | 0.677 | 0.818 | 0.823 | **0.794x** | 9.1% |
| RAG w/o Rerank | LangGraph / LlamaIndex | P95 | 1.011 | 1.349 | 0.988 | 1.121 | **1.109x** | 12.8% |
| RAG w/o Rerank | LangGraph / LlamaIndex | P99 | 1.006 | 1.411 | 0.929 | 1.142 | **1.108x** | 16.3% |
| RAG w/o Rerank | LangGraph / LlamaIndex | Avg | 1.006 | 1.217 | 0.994 | 1.018 | **1.055x** | 8.7% |
| RAG w/o Rerank | Ayo / LlamaIndex | P95 | 0.975 | 0.795 | 0.990 | 0.996 | **0.935x** | 8.9% |
| RAG w/o Rerank | Ayo / LlamaIndex | P99 | 0.976 | 0.824 | 0.911 | 0.966 | **0.917x** | 6.6% |
| RAG w/o Rerank | Ayo / LlamaIndex | Avg | 0.979 | 0.834 | 0.993 | 0.985 | **0.945x** | 6.9% |
| RAG w/o Rerank | HeraSys / LlamaIndex | P95 | 1.016 | 0.631 | 0.926 | 0.898 | **0.855x** | 16.5% |
| RAG w/o Rerank | HeraSys / LlamaIndex | P99 | 1.014 | 0.627 | 0.931 | 0.886 | **0.851x** | 16.7% |
| RAG w/o Rerank | HeraSys / LlamaIndex | Avg | 0.875 | 0.567 | 0.886 | 0.810 | **0.772x** | 16.4% |
| Web Search | LangGraph / LlamaIndex | P95 | 0.994 | 0.907 | 0.965 | 1.006 | **0.967x** | 4.0% |
| Web Search | LangGraph / LlamaIndex | P99 | 0.999 | 0.941 | 0.954 | 1.009 | **0.975x** | 3.0% |
| Web Search | LangGraph / LlamaIndex | Avg | 0.999 | 0.954 | 1.037 | 0.999 | **0.997x** | 2.9% |
| Web Search | Ayo / LlamaIndex | P95 | 0.987 | 0.691 | 0.838 | 0.991 | **0.868x** | 14.1% |
| Web Search | Ayo / LlamaIndex | P99 | 0.990 | 0.686 | 0.888 | 0.996 | **0.880x** | 14.1% |
| Web Search | Ayo / LlamaIndex | Avg | 0.992 | 0.774 | 0.712 | 0.921 | **0.843x** | 13.1% |
| Web Search | HeraSys / LlamaIndex | P95 | 1.004 | 0.405 | 0.674 | 0.827 | **0.690x** | 30.2% |
| Web Search | HeraSys / LlamaIndex | P99 | 1.011 | 0.405 | 0.687 | 0.837 | **0.697x** | 30.2% |
| Web Search | HeraSys / LlamaIndex | Avg | 0.895 | 0.403 | 0.510 | 0.677 | **0.594x** | 29.9% |
| Mixed Workload | LangGraph / LlamaIndex | P95 | 0.995 | 0.997 | 0.817 | 0.883 | **0.920x** | 8.3% |
| Mixed Workload | LangGraph / LlamaIndex | P99 | 1.006 | 0.995 | 0.835 | 0.866 | **0.922x** | 8.2% |
| Mixed Workload | LangGraph / LlamaIndex | Avg | 1.008 | 0.972 | 0.694 | 0.963 | **0.899x** | 13.8% |
| Mixed Workload | Ayo / LlamaIndex | P95 | 0.984 | 0.899 | 0.605 | 0.746 | **0.795x** | 18.0% |
| Mixed Workload | Ayo / LlamaIndex | P99 | 0.986 | 0.988 | 0.597 | 0.731 | **0.808x** | 20.4% |
| Mixed Workload | Ayo / LlamaIndex | Avg | 0.981 | 0.799 | 0.573 | 0.772 | **0.767x** | 18.5% |
| Mixed Workload | HeraSys / LlamaIndex | P95 | 0.994 | 0.409 | 0.444 | 0.655 | **0.586x** | 37.2% |
| Mixed Workload | HeraSys / LlamaIndex | P99 | 0.995 | 0.405 | 0.435 | 0.653 | **0.582x** | 37.9% |
| Mixed Workload | HeraSys / LlamaIndex | Avg | 0.847 | 0.459 | 0.431 | 0.629 | **0.570x** | 28.1% |

### C. Tail Ratio (`P99 / P95`) and Concurrency Utilization (`QPS * Avg / C`)

| Workflow | System | C=6 P99/P95 | C=30 P99/P95 | C=100 P99/P95 | C=300 P99/P95 | C=6 Util | C=30 Util | C=100 Util | C=300 Util |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RAG w/ Rerank | LangGraph | 1.004 | 1.003 | 1.062 | 1.039 | 0.227 | 0.314 | 0.422 | 0.493 |
| RAG w/ Rerank | LlamaIndex | 1.005 | 1.007 | 1.055 | 1.031 | 0.227 | 0.316 | 0.431 | 0.486 |
| RAG w/ Rerank | Ayo | 1.002 | 1.056 | 1.075 | 1.031 | 0.222 | 0.276 | 0.421 | 0.485 |
| RAG w/ Rerank | HeraSys | 1.002 | 1.022 | 1.026 | 1.046 | 0.197 | 0.221 | 0.371 | 0.446 |
| RAG w/o Rerank | LangGraph | 1.000 | 1.070 | 1.033 | 1.085 | 0.175 | 0.304 | 0.355 | 0.416 |
| RAG w/o Rerank | LlamaIndex | 1.006 | 1.023 | 1.098 | 1.066 | 0.174 | 0.246 | 0.355 | 0.448 |
| RAG w/o Rerank | Ayo | 1.007 | 1.060 | 1.011 | 1.034 | 0.171 | 0.239 | 0.377 | 0.466 |
| RAG w/o Rerank | HeraSys | 1.004 | 1.015 | 1.103 | 1.051 | 0.152 | 0.162 | 0.338 | 0.406 |
| Web Search | LangGraph | 1.007 | 1.074 | 1.019 | 1.039 | 0.248 | 0.425 | 0.577 | 0.513 |
| Web Search | LlamaIndex | 1.002 | 1.035 | 1.031 | 1.037 | 0.248 | 0.396 | 0.545 | 0.512 |
| Web Search | Ayo | 1.004 | 1.027 | 1.092 | 1.041 | 0.246 | 0.382 | 0.429 | 0.480 |
| Web Search | HeraSys | 1.009 | 1.036 | 1.052 | 1.049 | 0.221 | 0.242 | 0.359 | 0.410 |
| Mixed Workload | LangGraph | 1.011 | 1.033 | 1.063 | 1.021 | 0.228 | 0.310 | 0.394 | 0.524 |
| Mixed Workload | LlamaIndex | 1.000 | 1.035 | 1.039 | 1.041 | 0.227 | 0.311 | 0.445 | 0.478 |
| Mixed Workload | Ayo | 1.002 | 1.138 | 1.026 | 1.019 | 0.223 | 0.280 | 0.397 | 0.488 |
| Mixed Workload | HeraSys | 1.002 | 1.027 | 1.018 | 1.037 | 0.213 | 0.196 | 0.347 | 0.438 |
