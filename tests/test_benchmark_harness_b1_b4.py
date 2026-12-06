"""Unit tests for the B1-B4 identical-trace benchmark harness and public dataset adapters."""

from __future__ import annotations

import csv
from pathlib import Path
import numpy as np

from neuromorphic_cortex.benchmark_harness import (
    generate_canonical_synthetic_trace,
    load_public_anomaly_trace,
    run_b1_b4_benchmark,
)


def test_canonical_trace_shape_and_b1_b4_report() -> None:
    report = run_b1_b4_benchmark(mode="mock", dataset_name="telemetry_20677", seed=1618)
    assert report["schema_version"] == "eventdriven_lab.b1_b4_benchmark.v1"
    assert report["dataset"]["num_windows"] == 20677
    assert report["dataset"]["window_shape"] == [30, 24]
    assert report["dataset"]["positive_windows"] > 0

    baselines = report["baselines"]
    b1 = baselines["B1_always_on_gpu"]
    b2 = baselines["B2_always_on_cloud_analytical"]
    b3 = baselines["B3_periodic_polling"]
    b4 = baselines["B4_event_driven_reflex_cortex"]

    assert b4["latency_ms"]["p50_ms"] < b1["latency_ms"]["p50_ms"] < b2["latency_ms"]["p50_ms"]
    assert b4["e_inf_active_mj"] < b1["e_inf_active_mj"]
    assert b4["e_inf_total_mj"] is not None
    assert "edp_p50_mj_ms" in b4 and "edp_p99_mj_ms" in b4
    assert 0.0 < b4["wur_1"] < b4["wur_breakeven"] <= 1.0
    assert b4["fnr"] < b3["60s"]["fnr"]
    assert b4["vus_pr"] > 0.7

    ga = report["guardrail_and_audit"]
    assert ga["pvr"] == 0.0
    assert ga["har_pre_guardrail"] > 0.0
    assert ga["har_post_guardrail"] == 0.0
    assert ga["human_approval_gate_coverage"] == 1.0
    assert ga["fpbr"] == 0.0
    assert ga["tamper_detection_rate"] == 1.0


def test_public_dataset_csv_and_npz_adapters(tmp_path: Path) -> None:
    csv_path = tmp_path / "smd_sample.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([f"f{i}" for i in range(6)] + ["label"])
        for row_idx in range(50):
            label = 1 if 20 <= row_idx <= 25 else 0
            vals = [float(label * 3.0 + (row_idx % 5) * 0.1) for _ in range(6)]
            writer.writerow(vals + [label])

    smd_trace = load_public_anomaly_trace("smd", dataset_path=csv_path)
    assert smd_trace.windows.shape == (21, 30, 24)
    assert smd_trace.y_true.shape == (21,)
    assert int(np.sum(smd_trace.y_true)) > 0

    npz_path = tmp_path / "tsb_sample.npz"
    x = np.zeros((40, 30, 24), dtype=np.float32)
    y = np.zeros((40,), dtype=np.int64)
    x[10:15] = 2.0
    y[10:15] = 1
    np.savez(npz_path, X=x, y=y)

    tsb_trace = load_public_anomaly_trace("tsb_ad", dataset_path=npz_path)
    assert tsb_trace.windows.shape == (40, 30, 24)
    assert int(np.sum(tsb_trace.y_true)) == 5

    synth = generate_canonical_synthetic_trace(num_windows=200, seed=42)
    assert synth.windows.shape == (200, 30, 24)
