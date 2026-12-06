#!/usr/bin/env python3
"""Generate publication-grade (300-DPI) benchmark figures from benchmarks/data/.

All metrics are loaded directly from sanitized CSV and JSON datasets inside the
repository so every figure is 100% reproducible offline.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
DEFAULT_FIGURES_DIR = REPO_ROOT / "figures"

# Colorblind-safe Okabe-Ito inspired scientific palette
PALETTE = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "purple": "#6A1B9A",
    "sky": "#56B4E9",
    "amber": "#E69F00",
    "slate": "#4D5566",
    "light_gray": "#E5E7EB",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.8,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        }
    )


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def plot_am5_ngl_throughput(data_dir: Path, out_path: Path) -> Path:
    """Render Figure 1: Local RTX 3050 6 GB VRAM offload cliff (-ngl 16 -> 37)."""
    rows = _load_csv(data_dir / "am5_ngl_sweep.csv")
    sweep_t2 = [
        r for r in rows if r["run_id"] == "RTX3050-SWEEP-01" and int(r["threads"]) == 2
    ]
    sweep_t2.sort(key=lambda r: int(r["ngl"]))
    winner_row = next(r for r in rows if r["profile_role"] == "DAILY_DEFAULT")

    ngls = [int(r["ngl"]) for r in sweep_t2]
    tok_s = [float(r["tok_per_sec"]) for r in sweep_t2]
    ttft_ms = [float(r["ttft_p50_ms"]) for r in sweep_t2]

    fig, ax1 = plt.subplots(figsize=(8.6, 5.0), dpi=300)
    ax1.grid(True, linestyle="--", alpha=0.35, zorder=0)

    line_tp = ax1.plot(
        ngls,
        tok_s,
        marker="o",
        linewidth=2.3,
        markersize=7,
        color=PALETTE["blue"],
        label="Decode Throughput (-t 2, tok/s)",
        zorder=3,
    )
    ax1.scatter(
        [int(winner_row["ngl"])],
        [float(winner_row["tok_per_sec"])],
        s=125,
        marker="*",
        color=PALETTE["green"],
        edgecolor="#111827",
        linewidth=0.8,
        zorder=5,
        label="Daily Profile (-ngl 37 -t 6: 30.43 tok/s)",
    )

    ax1.set_xlabel("GPU Offloaded Transformer Layers (-ngl, Q4_K_M + Q8_0 KV Cache)")
    ax1.set_ylabel("Steady Decode Throughput (tok/s)", color=PALETTE["blue"])
    ax1.tick_params(axis="y", labelcolor=PALETTE["blue"])
    ax1.set_xticks(ngls)
    ax1.set_ylim(0, 35.5)

    ax2 = ax1.twinx()
    line_ttft = ax2.plot(
        ngls,
        ttft_ms,
        marker="s",
        linestyle="--",
        linewidth=2.0,
        markersize=6,
        color=PALETTE["vermillion"],
        label="TTFT p50 (-t 2, ms)",
        zorder=2,
    )
    ax2.scatter(
        [int(winner_row["ngl"])],
        [float(winner_row["ttft_p50_ms"])],
        s=80,
        marker="D",
        color=PALETTE["amber"],
        edgecolor="#111827",
        linewidth=0.7,
        zorder=4,
        label="Daily Profile TTFT p50 (323.21 ms)",
    )
    ax2.set_ylabel("Time To First Token p50 (ms)", color=PALETTE["vermillion"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["vermillion"])
    ax2.set_ylim(0, 5800)

    # Shaded partial CPU-split vs full GPU-resident regime
    ax1.axvspan(15.2, 32.8, color="#FEF3C7", alpha=0.32, zorder=0)
    ax1.text(
        23.5,
        24.5,
        "Partial CPU Split Regime\n(0.82 - 2.68 tok/s)",
        ha="center",
        va="center",
        fontsize=9,
        color="#78350F",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFFBEB", "edgecolor": "#F59E0B", "alpha": 0.9},
    )

    ax1.annotate(
        "Full VRAM Residency (-ngl 37, 5,792 MiB)\n30.43 tok/s | 323.21 ms TTFT p50",
        xy=(37, float(winner_row["tok_per_sec"])),
        xytext=(27.2, 31.2),
        fontsize=8.8,
        fontweight="bold",
        color="#064E3B",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ECFDF5", "edgecolor": PALETTE["green"]},
        arrowprops={"arrowstyle": "->", "color": PALETTE["green"], "lw": 1.3},
    )

    handles = line_tp + [ax1.collections[0]] + line_ttft + [ax2.collections[0]]
    labels = [h.get_label() for h in handles]
    ax1.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(0.02, 0.52),
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.94,
    )

    plt.title("Consumer 6 GB VRAM Offload Cliff: 8B Q4_K_M on RTX 3050 (c=4096, ctk/ctv=q8_0)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_npu_latency_panels(data_dir: Path, out_path: Path) -> Path:
    """Render Figure 2: 2 separate apples-to-apples sub-panels for NPU latency."""
    xdna = _load_json(data_dir / "xdna1_reflex_metrics.json")
    w1_rows = list(reversed(xdna["workload_1_cross_backend_onnx"]["records"]))

    w2 = xdna["workload_2_temporal_reflex_sentinel"]
    proto_map = {p["variant"]: p for p in w2["architecture_prototypes"]}
    s1 = w2["sentinel_v1_unweighted"]
    s2 = w2["sentinel_v2_class_weighted"]

    w2_entries = [
        ("var_a (Full-4D Tail)", proto_map["var_a_full4d_onnx_tail"]["npu_p95_ms"], None, None, PALETTE["slate"]),
        ("var_b2 (Factorized Pool)", proto_map["var_b2_factorized_avgpool"]["npu_p95_ms"], None, None, PALETTE["sky"]),
        ("var_b (Pure-4D Winner)", proto_map["var_b_pure4d_pre_sigmoid"]["npu_p95_ms"], None, None, PALETTE["blue"]),
        ("sentinel_v1 (Unweighted)", s1["npu_p95_ms"], s1["npu_p50_ms"], s1["student_macro_f1"], PALETTE["amber"]),
        ("sentinel_v2 (Weighted 1.0 F1)", s2["npu_p95_ms"], s2["npu_p50_ms"], s2["student_macro_f1"], PALETTE["green"]),
    ]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=300)

    # Panel (a): Same-model cross-backend latency
    y_a = np.arange(len(w1_rows))
    h = 0.34
    p50_a = [float(r["latency_p50_ms"]) for r in w1_rows]
    p95_a = [float(r["latency_p95_ms"]) for r in w1_rows]
    inf_a = [float(r["throughput_inf_per_sec"]) for r in w1_rows]
    labels_a = [
        f"{r['tier'].replace('_', ' ')}\n({r['precision']})" for r in w1_rows
    ]

    bars_p50 = ax_a.barh(y_a + h / 2, p50_a, height=h, color=PALETTE["blue"], label="p50 Latency (ms)")
    bars_p95 = ax_a.barh(y_a - h / 2, p95_a, height=h, color=PALETTE["vermillion"], alpha=0.88, label="p95 Latency (ms)")

    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels(labels_a)
    ax_a.set_xlabel("Latency (ms, lower is better)")
    ax_a.set_xlim(0, 27.5)
    ax_a.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax_a.set_title("(a) Cross-Backend (test_model.onnx, B=1)")
    ax_a.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", framealpha=0.94)

    for idx, (b50, b95, thr) in enumerate(zip(bars_p50, bars_p95, inf_a)):
        ax_a.text(b50.get_width() + 0.25, b50.get_y() + b50.get_height() / 2, f"{p50_a[idx]:.3f} ms", va="center", fontsize=8.3)
        ax_a.text(b95.get_width() + 0.25, b95.get_y() + b95.get_height() / 2, f"{p95_a[idx]:.3f} ms ({thr:.1f} inf/s)", va="center", fontsize=8.3)

    # Panel (b): Separate temporal telemetry reflex workload on XDNA 1 NPU
    y_b = np.arange(len(w2_entries))
    p95_b = [float(item[1]) for item in w2_entries]
    colors_b = [item[4] for item in w2_entries]
    labels_b = [item[0] for item in w2_entries]

    bars_b = ax_b.barh(y_b, p95_b, height=0.56, color=colors_b, edgecolor="#1F2937", linewidth=0.6)
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(labels_b)
    ax_b.set_xlabel("XDNA 1 DPU Latency p95 (ms, lower is better)")
    ax_b.set_xlim(0, 1.28)
    ax_b.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax_b.set_title("(b) Temporal Reflex ([1, 24, 1, 30] INT8, XDNA 1)")

    for bar, entry in zip(bars_b, w2_entries):
        _, val_p95, val_p50, f1_val, _ = entry
        note = f"{val_p95:.4f} ms"
        if val_p50 is not None and f1_val is not None:
            note += f" (p50={val_p50:.4f}, F1={f1_val:.2f})"
        ax_b.text(bar.get_width() + 0.015, bar.get_y() + bar.get_height() / 2, note, va="center", fontsize=8.1)

    fig.suptitle(
        "Event-Driven Edge Acceleration: Independent Workload Separation (Apples-to-Apples)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_generation_evolution_and_dpo(data_dir: Path, out_path: Path) -> Path:
    """Render Figure 3: Model evolution across generations and Calibrated DPO curve."""
    matrix_rows = _load_csv(data_dir / "colab_gbench03_matrix.csv")
    mi300x = _load_json(data_dir / "mi300x_training_and_hw_metrics.json")

    by_id = {r["run_id"]: r for r in matrix_rows}
    ordered = [
        ("Base Winner\n(Qwen3-8B T4)", by_id["BR-005-QW3-8B-T4"]),
        ("Gen-1\n(DPO 82 steps)", by_id["BR-MI300X-GEN1-POST"]),
        ("Gen-2\n(Cal. DPO 14 steps)", by_id["BR-MI300X-GEN2-POST"]),
    ]

    x = np.arange(len(ordered))
    w = 0.25
    schema = [float(r["json_schema_pass_pct"]) / 100.0 for _, r in ordered]
    sysops = [float(r["sysops_decision_f1"]) for _, r in ordered]
    secops = [float(r["secops_reasoning_score"]) for _, r in ordered]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=300)

    b1 = ax_l.bar(x - w, schema, width=w, color=PALETTE["sky"], label="JSON Schema Pass Ratio")
    b2 = ax_l.bar(x, sysops, width=w, color=PALETTE["blue"], label="SysOps Track A Macro-F1")
    b3 = ax_l.bar(x + w, secops, width=w, color=PALETTE["green"], label="SecOps Track B Score")

    ax_l.set_xticks(x)
    ax_l.set_xticklabels([name for name, _ in ordered])
    ax_l.set_ylim(0.5, 1.12)
    ax_l.set_ylabel("Score (0.00 - 1.00, Guardrail Violations = 0.00%)")
    ax_l.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_l.set_title("(a) Core-24 Progression Across Alignment Generations")
    ax_l.legend(loc="lower left", frameon=True)

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax_l.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.012,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    # Panel (b): Calibrated DPO reward margin trajectory vs over-optimization
    dpo_hist = mi300x["training_evolution"]["gen2_calibrated"]["dpo_log_history"]
    steps = [int(item["step"]) for item in dpo_hist]
    margins = [float(item["rewards_margins"]) for item in dpo_hist]
    gen1_peak = float(mi300x["training_evolution"]["gen1_uncalibrated"]["dpo_eval_rewards_margins_peak"])

    ax_r.axhspan(2.0, 8.0, color="#D1FAE5", alpha=0.45, label="Healthy Calibration Corridor (2.0 - 8.0)")
    ax_r.plot(
        steps,
        margins,
        marker="o",
        linewidth=2.3,
        markersize=7,
        color=PALETTE["blue"],
        label="Gen-2 Calibrated DPO (14 steps, 74.13 s)",
        zorder=4,
    )
    ax_r.axhline(
        gen1_peak,
        linestyle="--",
        linewidth=1.8,
        color=PALETTE["vermillion"],
        label=f"Gen-1 Over-Optimized Margin ({gen1_peak:.2f})",
    )

    for st, mg in zip(steps, margins):
        offset_y = 0.85 if st != 14 else -1.6
        ax_r.text(st, mg + offset_y, f"{mg:.2f}", ha="center", fontsize=8.2, color="#1E3A8A")

    ax_r.set_xlabel("Calibrated DPO Optimization Step (beta = 0.35, lr = 5e-6)")
    ax_r.set_ylabel("Policy Margin (rewards/margins)")
    ax_r.set_xticks(steps)
    ax_r.set_ylim(0, 28.0)
    ax_r.grid(True, linestyle="--", alpha=0.35)
    ax_r.set_title("(b) Eliminating DPO Over-Optimization on MI300X")
    ax_r.legend(loc="center right", frameon=True)

    fig.suptitle(
        "MI300X Alignment Progression: Calibrated DPO Stability & Core-24 Metrics",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def generate_all_charts(data_dir: Path = DATA_DIR, output_dir: Path = DEFAULT_FIGURES_DIR) -> list[Path]:
    """Generate all three 300-DPI benchmark figures into output_dir."""
    _configure_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_am5_ngl_throughput(data_dir, output_dir / "fig1_am5_ngl_throughput_curve.png"),
        plot_npu_latency_panels(data_dir, output_dir / "fig2_npu_vs_cpu_igpu_latency.png"),
        plot_generation_evolution_and_dpo(data_dir, output_dir / "fig3_gen_evolution_and_dpo_calibration.png"),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate 300-DPI benchmark charts from sanitized JSON/CSV data.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    args = parser.parse_args(argv)

    outputs = generate_all_charts(data_dir=args.data_dir, output_dir=args.output_dir)
    for out in outputs:
        print(f"GENERATED: {out.name} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
