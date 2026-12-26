#!/usr/bin/env python3
"""Build REPORT.md, CSV tables and plots from a benchmark suite directory.

Reads summary.json files written by scripts/run_benchmark_suite.sh.
Use --plot-json to render the figures from an existing all_tables.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

WORKLOADS = [
    ("rag_rerank", "RAG w/ Rerank"),
    ("rag", "RAG w/o Rerank"),
    ("web_search", "Web Search"),
    ("mixed", "Mixed Workload"),
]
SYSTEMS = [
    ("langgraph", "LangGraph"),
    ("llamaindex", "LlamaIndex"),
    ("ayo", "Ayo"),
    ("HeraSys", "HeraSys"),
]
CONCURRENCIES = [6, 30, 100, 300]


def load_summary(path: Path):
    if not path.exists():
        return []
    aliases = {"Ayo": "ayo", "herasys": "HeraSys"}
    rows = json.loads(path.read_text())
    for row in rows:
        if isinstance(row, dict) and row.get("variant") in aliases:
            row["variant"] = aliases[row["variant"]]
    return rows


def format_num(value, digits=2):
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def geom_mean(vals: list[float]) -> float | None:
    pos = [v for v in vals if v is not None and v > 0]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def coeff_var(vals: list[float]) -> float | None:
    clean = [v for v in vals if v is not None]
    if len(clean) < 2:
        return None
    mu = statistics.fmean(clean)
    if mu == 0:
        return None
    return statistics.pstdev(clean) / abs(mu)


def render_plots(all_json: dict, out_dir: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    main_raw = all_json.get("main", {})
    main = {}
    for k, v in main_raw.items():
        w, s, c_str = k.split(":")
        main[(w, s, int(c_str.lstrip("c")))] = v
    ablation = all_json.get("ablation", {})
    dup_sweep = all_json.get("duplicate_rate_sensitivity", {})
    web_unb = all_json.get("web_search_unbounded", {})

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    colors = {
        "langgraph": "#DD8452",
        "llamaindex": "#4C72B0",
        "ayo": "#55A868",
        "HeraSys": "#C44E52",
    }
    markers = {
        "langgraph": "s",
        "llamaindex": "^",
        "ayo": "D",
        "HeraSys": "o",
    }

    # Average Latency Scaling
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.6), sharey=False)
    for ax, (w_key, w_label) in zip(axes, WORKLOADS):
        for s_key, s_label in SYSTEMS:
            xs = [i for i, c in enumerate(CONCURRENCIES) if (w_key, s_key, c) in main]
            ys = [main[(w_key, s_key, CONCURRENCIES[i])]["mean_s"] for i in xs]
            if xs:
                ax.plot(
                    xs,
                    ys,
                    marker=markers[s_key],
                    linewidth=2.0,
                    markersize=5.5,
                    label=s_label,
                    color=colors[s_key],
                )
        ax.set_title(w_label, fontweight="bold")
        ax.set_xticks(range(len(CONCURRENCIES)))
        ax.set_xticklabels([str(c) for c in CONCURRENCIES])
        ax.set_xlabel("Concurrency")
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Average Latency (s)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "avg_latency_scaling.png", dpi=220)
    plt.close(fig)

    # Throughput Scaling
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
    for ax, (w_key, w_label) in zip(axes.flat, WORKLOADS):
        width = 0.2
        x_base = list(range(len(CONCURRENCIES)))
        for idx, (s_key, s_label) in enumerate(SYSTEMS):
            ys = [
                main[(w_key, s_key, c)]["qps"] if (w_key, s_key, c) in main else 0.0
                for c in CONCURRENCIES
            ]
            ax.bar(
                [x + (idx - 1.5) * width for x in x_base],
                ys,
                width=width,
                label=s_label,
                color=colors[s_key],
                edgecolor="white",
                linewidth=0.5,
            )
        ax.set_title(w_label, fontweight="bold")
        ax.set_xticks(x_base)
        ax.set_xticklabels([str(c) for c in CONCURRENCIES])
        ax.set_xlabel("Concurrency")
        ax.set_ylabel("Throughput (QPS)")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "throughput_scaling.png", dpi=220)
    plt.close(fig)

    # Component Ablation
    if ablation:
        keys = [
            ("HeraSys", "HeraSys"),
            ("no_fusion", "w/o Fusion"),
            ("fcfs", "w/ FCFS"),
            ("srtf", "w/ SRTF"),
        ]
        present = [(k, lbl) for k, lbl in keys if k in ablation]
        ab_colors = ["#C44E52", "#4C72B0", "#55A868", "#DD8452"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
        width = 0.19
        metrics = [("p50_s", "P50"), ("p95_s", "P95"), ("p99_s", "P99")]
        for i, (k, lbl) in enumerate(present):
            vals = [ablation[k][m] for m, _ in metrics]
            ax1.bar(
                [
                    x + (i - (len(present) - 1) / 2.0) * width
                    for x in range(len(metrics))
                ],
                vals,
                width=width,
                label=lbl,
                color=ab_colors[i % len(ab_colors)],
                edgecolor="white",
            )
        ax1.set_title("Latency Breakdown (Mixed Workload, C=100)", fontweight="bold")
        ax1.set_xticks(range(len(metrics)))
        ax1.set_xticklabels([m_lbl for _, m_lbl in metrics])
        ax1.set_ylabel("Latency (s)")
        ax1.legend(frameon=False)
        ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

        labels = [lbl for _, lbl in present]
        qps_vals = [ablation[k]["qps"] for k, _ in present]
        avg_vals = [ablation[k]["mean_s"] for k, _ in present]
        ax2.bar(labels, qps_vals, width=0.48, color="#4C72B0", alpha=0.88, label="QPS")
        ax2.set_title("Throughput vs. Average Latency", fontweight="bold")
        ax2.set_ylabel("Throughput (QPS)", color="#4C72B0")
        ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax2b = ax2.twinx()
        ax2b.spines["top"].set_visible(False)
        ax2b.plot(
            labels,
            avg_vals,
            color="#C44E52",
            marker="o",
            linewidth=2.2,
            label="Avg Latency (s)",
        )
        ax2b.set_ylabel("Avg Latency (s)", color="#C44E52")
        fig.tight_layout()
        fig.savefig(out_dir / "ablation_mixed.png", dpi=220)
        plt.close(fig)

    # Duplicate-Rate Sensitivity
    if dup_sweep:
        pcts = sorted(int(k) for k in dup_sweep)
        p50s = [dup_sweep[str(p)]["p50_s"] for p in pcts]
        p99s = [dup_sweep[str(p)]["p99_s"] for p in pcts]
        avgs = [dup_sweep[str(p)]["mean_s"] for p in pcts]
        qpss = [dup_sweep[str(p)]["qps"] for p in pcts]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
        ax1.plot(pcts, p99s, marker="o", linewidth=2, color="#C44E52", label="P99")
        ax1.plot(pcts, avgs, marker="s", linewidth=2, color="#4C72B0", label="Avg")
        ax1.plot(pcts, p50s, marker="^", linewidth=2, color="#55A868", label="P50")
        ax1.set_title("Latency vs. Duplicate Ratio (Mixed Workload, C=100)", fontweight="bold")
        ax1.set_xlabel("Duplicate Query Ratio (%)")
        ax1.set_ylabel("Latency (s)")
        ax1.legend(frameon=False)
        ax1.grid(True, linestyle="--", alpha=0.35)

        ax2.plot(pcts, qpss, marker="D", linewidth=2.2, color="#C44E52")
        ax2.set_title("Service Throughput vs. Duplicate Ratio", fontweight="bold")
        ax2.set_xlabel("Duplicate Query Ratio (%)")
        ax2.set_ylabel("Throughput (QPS)")
        ax2.grid(True, linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(out_dir / "duplicate_rate_sensitivity.png", dpi=220)
        plt.close(fig)

    # External Search Rate-Limited vs Unbounded
    if web_unb:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        for ax, c in zip(axes, (30, 100)):
            x = list(range(len(SYSTEMS)))
            w = 0.35
            lim_p99 = [
                main[("web_search", s_key, c)]["p99_s"]
                if ("web_search", s_key, c) in main
                else 0.0
                for s_key, _ in SYSTEMS
            ]
            unb_p99 = [
                web_unb[f"{s_key}:c{c}"]["p99_s"]
                if f"{s_key}:c{c}" in web_unb
                else 0.0
                for s_key, _ in SYSTEMS
            ]
            ax.bar(
                [i - w / 2 for i in x],
                lim_p99,
                width=w,
                label="Rate-Limited",
                color="#4C72B0",
            )
            ax.bar(
                [i + w / 2 for i in x],
                unb_p99,
                width=w,
                label="No-Limit",
                color="#C44E52",
            )
            ax.set_title(f"Web Search P99 (C={c})", fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels([lbl for _, lbl in SYSTEMS])
            ax.set_ylabel("P99 Latency (s)")
            ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        axes[0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / "web_search_rate_limit.png", dpi=220)
        plt.close(fig)


def build_report(root: Path):
    main = {}
    for c in CONCURRENCIES:
        stage_dir = root / f"concurrency_{c}"
        for row in load_summary(stage_dir / "summary.json"):
            key = (row["workload"], row["variant"], row["concurrency"])
            main[key] = row

    ablation = {
        row["variant"]: row for row in load_summary(root / "ablation" / "summary.json")
    }
    adaptive_low = {
        row["variant"]: row
        for row in load_summary(root / "adaptive_low" / "summary.json")
    }
    adaptive_high = {
        row["variant"]: row
        for row in load_summary(root / "adaptive_high" / "summary.json")
    }
    sensitivity = {
        row["variant"]: row
        for row in load_summary(root / "sensitivity" / "summary.json")
    }

    dup_rows = []
    for dup in ("0.0", "0.05", "0.10", "0.15", "0.20"):
        tag = dup.replace(".", "_")
        rows = load_summary(root / f"duplicate_{tag}" / "summary.json")
        if rows:
            dup_rows.append((int(round(float(dup) * 100)), rows[0]))

    web_unbounded = {}
    for c in (30, 100):
        for row in load_summary(root / f"web_unbounded_c{c}" / "summary.json"):
            web_unbounded[(row["variant"], c)] = row

    overhead = {}
    c6_hera = main.get(("rag_rerank", "HeraSys", 6))
    if c6_hera:
        n_req = max(1, c6_hera.get("completed", 1))
        for k, v in c6_hera.get("scheduler_overhead_s", {}).items():
            overhead[k] = round(v / n_req * 1000.0, 3)

    lines = [
        "# HeraSys End-to-End Benchmark Report",
        "",
        "Models: `Meta-Llama-3-8B`, `bge-large-en-v1.5`, `bge-reranker-large`. Vector store: PostgreSQL + `pgvector`.",
        "",
        "## 1. End-to-End Tail Latency (P95 / P99, seconds)",
        "",
        "| Workflow | System | C=6 P95 | C=6 P99 | C=30 P95 | C=30 P99 | C=100 P95 | C=100 P99 | C=300 P95 | C=300 P99 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    csv_rows = []
    for w_key, w_label in WORKLOADS:
        for s_key, s_label in SYSTEMS:
            vals = []
            for c in CONCURRENCIES:
                r = main.get((w_key, s_key, c))
                vals.append(format_num(r["p95_s"]) if r else "-")
                vals.append(format_num(r["p99_s"]) if r else "-")
                if r:
                    csv_rows.append(
                        {
                            "workload": w_label,
                            "concurrency": c,
                            "system": s_label,
                            "p50_s": round(r["p50_s"], 3),
                            "p95_s": round(r["p95_s"], 3),
                            "p99_s": round(r["p99_s"], 3),
                            "avg_s": round(r["mean_s"], 3),
                            "qps": round(r["qps"], 3),
                            "nodes": round(r["mean_logical_nodes"], 2),
                            "reused_nodes": r["reused_nodes"],
                            "failed": r["failed"],
                        }
                    )
            lines.append(f"| {w_label} | {s_label} | " + " | ".join(vals) + " |")
        sp_vals = []
        for c in CONCURRENCIES:
            lg = main.get((w_key, "langgraph", c))
            hs = main.get((w_key, "HeraSys", c))
            if lg and hs and hs["p95_s"] and hs["p99_s"]:
                sp_vals.append(f"{lg['p95_s'] / hs['p95_s']:.2f}x")
                sp_vals.append(f"{lg['p99_s'] / hs['p99_s']:.2f}x")
            else:
                sp_vals.extend(["-", "-"])
        lines.append(
            f"| {w_label} | **Speedup (vs LangGraph)** | "
            + " | ".join(f"**{v}**" for v in sp_vals)
            + " |"
        )

    lines += [
        "",
        "## 2. End-to-End Average Latency (s) and Service Throughput (QPS)",
        "",
        "| Workflow | System | C=6 Avg | C=6 QPS | C=30 Avg | C=30 QPS | C=100 Avg | C=100 QPS | C=300 Avg | C=300 QPS |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for w_key, w_label in WORKLOADS:
        for s_key, s_label in SYSTEMS:
            vals = []
            for c in CONCURRENCIES:
                r = main.get((w_key, s_key, c))
                vals.append(format_num(r["mean_s"]) if r else "-")
                vals.append(format_num(r["qps"]) if r else "-")
            lines.append(f"| {w_label} | {s_label} | " + " | ".join(vals) + " |")

    if ablation:
        lines += [
            "",
            "## 3. Ablation Study of Core Components (Mixed Workload, C=100)",
            "",
            "| Configuration | P50 (s) | P95 (s) | P99 (s) | Avg Time (s) | QPS | Reused Nodes |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for key, label in [
            ("HeraSys", "HeraSys"),
            ("no_fusion", "w/o Fusion"),
            ("fcfs", "w/ FCFS"),
            ("srtf", "w/ SRTF"),
        ]:
            r = ablation.get(key)
            if r:
                lines.append(
                    f"| {label} | {r['p50_s']:.2f} | {r['p95_s']:.2f} | {r['p99_s']:.2f} | {r['mean_s']:.2f} | {r['qps']:.2f} | {r['reused_nodes']} |"
                )

    if adaptive_low or adaptive_high:
        lines += [
            "",
            "## 4. Adaptive Pipeline Decomposition (RAG w/ Rerank)",
            "",
            "| Load | Config | Avg Nodes/Query | Avg Latency (s) | P95 (s) | P99 (s) | QPS |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for load_label, bucket in [
            ("Low (C=6)", adaptive_low),
            ("High (C=100)", adaptive_high),
        ]:
            for key, label in [
                ("ayo", "Ayo"),
                ("no_adaptive", "HeraSys (w/o)"),
                ("HeraSys", "HeraSys"),
            ]:
                r = bucket.get(key)
                if r:
                    lines.append(
                        f"| {load_label} | {label} | {r['mean_logical_nodes']:.1f} | {r['mean_s']:.2f} | {r['p95_s']:.2f} | {r['p99_s']:.2f} | {r['qps']:.2f} |"
                    )

    if sensitivity:
        lines += [
            "",
            "## 5. Parameter Sensitivity (Mixed Workload, C=100)",
            "",
            "| Config | P50 (s) | P95 (s) | P99 (s) | Avg (s) | QPS |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for key, label in [
            ("default", "Default"),
            ("short_first", "Short-first"),
            ("throughput", "Throughput"),
            ("tail_fairness", "Tail-fairness"),
        ]:
            r = sensitivity.get(key)
            if r:
                lines.append(
                    f"| {label} | {r['p50_s']:.2f} | {r['p95_s']:.2f} | {r['p99_s']:.2f} | {r['mean_s']:.2f} | {r['qps']:.2f} |"
                )

    if dup_rows:
        p50_zero = dup_rows[0][1]["p50_s"] if dup_rows[0][0] == 0 else None
        base_mixed = [
            main.get(("mixed", s, 100))
            for s in ("langgraph", "llamaindex", "ayo")
            if main.get(("mixed", s, 100))
        ]
        lines += [
            "",
            "## 6. Duplicate-Ratio Sensitivity (Mixed Workload, C=100)",
            "",
            "| Duplicate Ratio (%) | P50 (s) vs 0% | P99 (s) vs baselines | Avg Time (s) vs baselines | QPS vs baselines | Reused Nodes |",
            "| ---: | :--- | :--- | :--- | :--- | ---: |",
        ]
        for pct, r in dup_rows:
            p50_txt = f"{r['p50_s']:.2f}"
            if p50_zero and r["p50_s"] > 0:
                p50_txt += f" ({p50_zero / r['p50_s']:.2f}x)"
            if base_mixed:
                p99_sp = [b["p99_s"] / r["p99_s"] for b in base_mixed if r["p99_s"] > 0]
                avg_sp = [
                    b["mean_s"] / r["mean_s"] for b in base_mixed if r["mean_s"] > 0
                ]
                qps_sp = [r["qps"] / b["qps"] for b in base_mixed if b["qps"] > 0]
                p99_txt = f"{r['p99_s']:.2f} ({min(p99_sp):.2f}x-{max(p99_sp):.2f}x)"
                avg_txt = f"{r['mean_s']:.2f} ({min(avg_sp):.2f}x-{max(avg_sp):.2f}x)"
                qps_txt = f"{r['qps']:.2f} ({min(qps_sp):.2f}x-{max(qps_sp):.2f}x)"
            else:
                p99_txt = f"{r['p99_s']:.2f}"
                avg_txt = f"{r['mean_s']:.2f}"
                qps_txt = f"{r['qps']:.2f}"
            lines.append(
                f"| {pct}% | {p50_txt} | {p99_txt} | {avg_txt} | {qps_txt} | {r['reused_nodes']} |"
            )

    if web_unbounded:
        lines += [
            "",
            "## 7. Web Search: Rate-Limited vs. No API Limit",
            "",
            "| Concurrency | System | Limit P99 (s) | Limit QPS | No-Limit P99 (s) | No-Limit QPS |",
            "| ---: | :--- | ---: | ---: | ---: | ---: |",
        ]
        for c in (30, 100):
            for s_key, s_label in SYSTEMS:
                lim = main.get(("web_search", s_key, c))
                unb = web_unbounded.get((s_key, c))
                if lim or unb:
                    lp99 = format_num(lim["p99_s"]) if lim else "-"
                    lqps = format_num(lim["qps"]) if lim else "-"
                    up99 = format_num(unb["p99_s"]) if unb else "-"
                    uqps = format_num(unb["qps"]) if unb else "-"
                    lines.append(
                        f"| {c} | {s_label} | {lp99} | {lqps} | {up99} | {uqps} |"
                    )

    if overhead:
        total_ms = sum(overhead.values())
        control_only_ms = sum(v for k, v in overhead.items() if k != "retire_wall_s")
        lines += [
            "",
            "## 8. Control-Path Overhead Breakdown (RAG w/ Rerank, C=6, ms/query)",
            "",
            "| Phase | Cost (ms/query) |",
            "| :--- | ---: |",
        ]
        for k, v in sorted(overhead.items()):
            lines.append(f"| {k} | {v:.3f} |")
        lines.append(
            f"| **Control-path (excl. async KV release RPC)** | **{control_only_ms:.3f}** |"
        )
        lines.append(f"| **Total scheduler + retire wall time** | **{total_ms:.3f}** |")

    # Section 9: summary statistics
    norm_rows = []
    lines += [
        "",
        "## 9. Summary Statistics",
        "",
        "### A. Cross-Workflow Normalized Ratios (Relative to Each System's `RAG w/ Rerank`, Geometric Mean & CV)",
        "",
        "| System | Ratio Pair | Metric | C=6 | C=30 | C=100 | C=300 | GeoMean | CV (%) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s_key, s_label in SYSTEMS:
        for w_key, w_label in WORKLOADS[1:]:
            for m_key, m_label in [("p95_s", "P95"), ("p99_s", "P99"), ("mean_s", "Avg")]:
                ratios = []
                for c in CONCURRENCIES:
                    num = main.get((w_key, s_key, c))
                    den = main.get(("rag_rerank", s_key, c))
                    r_val = (
                        num[m_key] / den[m_key]
                        if num and den and den[m_key] > 0
                        else None
                    )
                    ratios.append(r_val)
                gm = geom_mean(ratios)
                cv = coeff_var(ratios)
                if gm is not None:
                    row_obj = {
                        "category": "cross_workflow",
                        "group": s_label,
                        "comparison": f"{w_label} / RAG w/ Rerank",
                        "metric": m_label,
                        "c6": round(ratios[0], 4) if ratios[0] is not None else "",
                        "c30": round(ratios[1], 4) if ratios[1] is not None else "",
                        "c100": round(ratios[2], 4) if ratios[2] is not None else "",
                        "c300": round(ratios[3], 4) if ratios[3] is not None else "",
                        "geomean": round(gm, 4),
                        "cv_pct": round(cv * 100.0, 2) if cv is not None else "",
                    }
                    norm_rows.append(row_obj)
                    cv_str = format_num(cv * 100.0 if cv is not None else None, 1)
                    lines.append(
                        f"| {s_label} | {w_label} / RAG w/ Rerank | {m_label} | "
                        + " | ".join(format_num(v, 3) for v in ratios)
                        + f" | **{gm:.3f}x** | {cv_str}% |"
                    )

    lines += [
        "",
        "### B. Cross-System Normalized Ratios (Relative to `LlamaIndex`, Geometric Mean & CV)",
        "",
        "| Workflow | System / LlamaIndex | Metric | C=6 | C=30 | C=100 | C=300 | GeoMean | CV (%) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for w_key, w_label in WORKLOADS:
        for s_key, s_label in [
            ("langgraph", "LangGraph"),
            ("ayo", "Ayo"),
            ("HeraSys", "HeraSys"),
        ]:
            for m_key, m_label in [("p95_s", "P95"), ("p99_s", "P99"), ("mean_s", "Avg")]:
                ratios = []
                for c in CONCURRENCIES:
                    num = main.get((w_key, s_key, c))
                    den = main.get((w_key, "llamaindex", c))
                    r_val = (
                        num[m_key] / den[m_key]
                        if num and den and den[m_key] > 0
                        else None
                    )
                    ratios.append(r_val)
                gm = geom_mean(ratios)
                cv = coeff_var(ratios)
                if gm is not None:
                    norm_rows.append(
                        {
                            "category": "cross_system",
                            "group": w_label,
                            "comparison": f"{s_label} / LlamaIndex",
                            "metric": m_label,
                            "c6": round(ratios[0], 4) if ratios[0] is not None else "",
                            "c30": round(ratios[1], 4) if ratios[1] is not None else "",
                            "c100": round(ratios[2], 4) if ratios[2] is not None else "",
                            "c300": round(ratios[3], 4) if ratios[3] is not None else "",
                            "geomean": round(gm, 4),
                            "cv_pct": round(cv * 100.0, 2) if cv is not None else "",
                        }
                    )
                    cv_str = format_num(cv * 100.0 if cv is not None else None, 1)
                    lines.append(
                        f"| {w_label} | {s_label} / LlamaIndex | {m_label} | "
                        + " | ".join(format_num(v, 3) for v in ratios)
                        + f" | **{gm:.3f}x** | {cv_str}% |"
                    )

    lines += [
        "",
        "### C. Tail Ratio (`P99 / P95`) and Concurrency Utilization (`QPS * Avg / C`)",
        "",
        "| Workflow | System | C=6 P99/P95 | C=30 P99/P95 | C=100 P99/P95 | C=300 P99/P95 | C=6 Util | C=30 Util | C=100 Util | C=300 Util |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for w_key, w_label in WORKLOADS:
        for s_key, s_label in SYSTEMS:
            tp_vals, util_vals = [], []
            for c in CONCURRENCIES:
                r = main.get((w_key, s_key, c))
                if r and r["p95_s"] > 0:
                    tp_vals.append(f"{r['p99_s'] / r['p95_s']:.3f}")
                    util_vals.append(f"{r['qps'] * r['mean_s'] / c:.3f}")
                else:
                    tp_vals.append("-")
                    util_vals.append("-")
            lines.append(
                f"| {w_label} | {s_label} | " + " | ".join(tp_vals + util_vals) + " |"
            )

    (root / "REPORT.md").write_text("\n".join(lines) + "\n")

    if csv_rows:
        with (root / "main_metrics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(csv_rows)

    if norm_rows:
        with (root / "normalized_scaling.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(norm_rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(norm_rows)

    all_json = {
        "main": {f"{w}:{s}:c{c}": r for (w, s, c), r in main.items()},
        "ablation": ablation,
        "adaptive_low": adaptive_low,
        "adaptive_high": adaptive_high,
        "sensitivity": sensitivity,
        "duplicate_rate_sensitivity": {str(pct): r for pct, r in dup_rows},
        "web_search_unbounded": {f"{s}:c{c}": r for (s, c), r in web_unbounded.items()},
        "control_overhead_ms": overhead,
        "normalized_scaling": norm_rows,
    }
    (root / "all_tables.json").write_text(json.dumps(all_json, indent=2) + "\n")

    try:
        render_plots(all_json, root)
        print("Rendered PNG figures successfully.")
    except Exception as exc:
        print(f"Plotting skipped ({exc}); use --plot-json on a host with matplotlib.")

    print(
        f"Wrote {root / 'REPORT.md'}, {root / 'all_tables.json'}, "
        f"{root / 'main_metrics.csv'}, {root / 'normalized_scaling.csv'}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", nargs="?", default="results/benchmark_suite")
    parser.add_argument(
        "--plot-json",
        type=Path,
        default=None,
        help="Render figures directly from an existing all_tables.json into result_dir",
    )
    args = parser.parse_args()
    out_dir = Path(args.result_dir)
    if args.plot_json is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        render_plots(json.loads(args.plot_json.read_text()), out_dir)
        print(f"Rendered figures into {out_dir}")
    else:
        build_report(out_dir)


if __name__ == "__main__":
    main()
