"""Offline repository integrity, benchmark parity, and sanitization tests."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_public_sanitization import audit_repo  # noqa: E402
from generate_benchmark_charts import generate_all_charts  # noqa: E402


REQUIRED_FILES = (
    "README.md",
    "LICENSE",
    "NOTICE",
    ".gitignore",
    "pyproject.toml",
    "CITATION.cff",
    "docs/ARCHITECTURE_4TIER_HETEROGENEOUS.md",
    "docs/EXPERIMENTAL_FINDINGS_AND_LESSONS.md",
    "docs/REPRODUCIBILITY_AND_HARDWARE_SPEC.md",
    "benchmarks/data/am5_ngl_sweep.csv",
    "benchmarks/data/artifact_sha256_manifest.json",
    "benchmarks/data/colab_gbench03_matrix.csv",
    "benchmarks/data/mi300x_training_and_hw_metrics.json",
    "benchmarks/data/xdna1_reflex_metrics.json",
    "figures/fig1_am5_ngl_throughput_curve.png",
    "figures/fig2_npu_vs_cpu_igpu_latency.png",
    "figures/fig3_gen_evolution_and_dpo_calibration.png",
    "scripts/generate_benchmark_charts.py",
    "scripts/audit_public_sanitization.py",
    "tests/test_repo_integrity_and_sanitization.py",
)

INTERNAL_JARGON_PATTERNS = (
    re.compile(r"(?i)strict\s+ring\s+[ab]"),
    re.compile(r"(?i)zero[- ]pii\s+gate"),
    re.compile(r"(?i)\b\d+\.\d+\s*cu\b"),
    re.compile(r"(?i)\b" + "delta_" + "cu" + r"\b"),
    re.compile(r"(?i)\b" + "cost_" + "cu" + r"\b"),
    re.compile(r"(?i)" + "thanatos" + "-"),
    re.compile(r"(?i)" + "STAGE" + "5A"),
    re.compile(r"(?i)" + "S2B_" + "DONE"),
    re.compile(r"\b26300\b"),
    re.compile(r"(?i)" + "Virtual " + "Commit"),
    re.compile(r"(?i)\b" + "date_" + "wib" + r"\b"),
    re.compile(r"(?i)" + "Integrasi " + "Voice"),
)


def test_required_files_and_metadata() -> None:
    for rel in REQUIRED_FILES:
        target = REPO_ROOT / rel
        assert target.is_file(), f"Missing required repository artifact: {rel}"

    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in license_text
    assert "Version 2.0" in license_text
    assert "APPENDIX: How to apply the Apache License to your work." in license_text
    assert "Copyright [yyyy] [name of copyright owner]" in license_text

    notice_text = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "Ahmad Rifa'i Wibisono (Goldcode1618)" in notice_text

    citation_text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "0009-0001-0120-5791" in citation_text
    assert "Apache-2.0" in citation_text
    assert "Teknik Elektro, FTII UHAMKA" in citation_text

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "https://github.com/Goldcode1618/amd-heterogeneous-ai-lab" in readme_text
    assert "![RTX 3050 6 GB Offload Cliff Curve](./figures/fig1_am5_ngl_throughput_curve.png)" in readme_text
    assert "![Edge Backend Latency and Temporal Reflex Comparison](./figures/fig2_npu_vs_cpu_igpu_latency.png)" in readme_text
    assert "![MI300X Alignment Progression and DPO Calibration](./figures/fig3_gen_evolution_and_dpo_calibration.png)" in readme_text

    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "PyYAML" not in pyproject_text


def test_benchmark_metrics_consistency() -> None:
    data_dir = REPO_ROOT / "benchmarks" / "data"

    # 1. NGL offload sweep parity
    with (data_dir / "am5_ngl_sweep.csv").open("r", encoding="utf-8", newline="") as fh:
        ngl_reader = csv.DictReader(fh)
        assert ngl_reader.fieldnames is not None
        assert "virtual_commit_gb" not in ngl_reader.fieldnames
        assert "cost_cu" not in ngl_reader.fieldnames
        ngl_rows = list(ngl_reader)
    winner = next(r for r in ngl_rows if r["profile_role"] == "DAILY_DEFAULT")
    assert int(winner["ngl"]) == 37
    assert int(winner["threads"]) == 6
    assert float(winner["tok_per_sec"]) == 30.43
    assert float(winner["ttft_p50_ms"]) == 323.21
    min_ngl16 = next(
        r for r in ngl_rows if r["run_id"] == "RTX3050-SWEEP-01" and int(r["ngl"]) == 16
    )
    assert float(min_ngl16["tok_per_sec"]) == 0.82

    # 2. XDNA 1 reflex metrics & separated workloads
    xdna = json.loads((data_dir / "xdna1_reflex_metrics.json").read_text(encoding="utf-8"))
    w1 = xdna["workload_1_cross_backend_onnx"]["records"]
    npu_rec = next(r for r in w1 if r["tier"] == "Edge_NPU")
    assert npu_rec["throughput_inf_per_sec"] == 343.779
    assert npu_rec["latency_p50_ms"] == 2.864

    s2 = xdna["workload_2_temporal_reflex_sentinel"]["sentinel_v2_class_weighted"]
    assert s2["teacher_macro_f1"] == 1.0
    assert s2["student_macro_f1"] == 1.0
    assert s2["hard_neg_fp_rate"] == 0.0
    assert s2["npu_p95_ms"] == 0.4372
    assert s2["silent_cpu_fallback_detected"] is False

    # 3. Cloud + MI300X matrix columns & clean schema
    with (data_dir / "colab_gbench03_matrix.csv").open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames is not None
        assert "benchmark_date" in reader.fieldnames
        assert "secops_reasoning_score" in reader.fieldnames
        assert "date_wib" not in reader.fieldnames
        assert "delta_cu" not in reader.fieldnames
        assert "cost_cu_per_1k_tok" not in reader.fieldnames
        mat_rows = list(reader)
    by_id = {r["run_id"]: r for r in mat_rows}
    assert float(by_id["BR-005-QW3-8B-T4"]["sysops_decision_f1"]) == 1.0
    assert float(by_id["BR-MI300X-GEN2-POST"]["sysops_decision_f1"]) == 0.875
    assert float(by_id["BR-MI300X-GEN2-POST"]["guardrail_violation_pct"]) == 0.0
    assert by_id["LOCAL-PROFILE-RTX3050"]["status"] == "LOCAL_DAILY_WINNER"

    # 4. MI300X hardware + DPO calibration progression
    mi300x = json.loads((data_dir / "mi300x_training_and_hw_metrics.json").read_text(encoding="utf-8"))
    assert mi300x["hardware_microbenchmarks"]["metrics"]["fp8_e4m3fnuz_gemm_16384_tflops"] == 1111.941
    assert mi300x["hardware_microbenchmarks"]["metrics"]["hbm3_d2d_copy_4096mb_gb_per_s"] == 3929.2
    cal_dpo = mi300x["training_evolution"]["gen2_calibrated"]
    assert cal_dpo["dpo_runtime_sec"] == 74.1296
    assert [d["step"] for d in cal_dpo["dpo_log_history"]] == [2, 4, 6, 8, 10, 12, 14]

    # 5. SHA-256 artifact manifest + live repository dataset checksum parity
    manifest = json.loads((data_dir / "artifact_sha256_manifest.json").read_text(encoding="utf-8"))
    assert manifest["file_count"] == 41
    assert len(manifest["files"]) == 41
    assert manifest["total_bytes"] == 6450481040
    assert sum(entry["bytes"] for entry in manifest["files"].values()) == manifest["total_bytes"]
    for name, entry in manifest["files"].items():
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), f"Invalid SHA-256 for {name}"

    ds_hashes = manifest["repository_datasets_sha256"]
    assert len(ds_hashes) == 4
    for filename, expected in ds_hashes.items():
        actual_path = data_dir / filename
        assert actual_path.is_file()
        raw = actual_path.read_bytes()
        assert len(raw) == expected["bytes"], f"Byte mismatch for {filename}"
        assert hashlib.sha256(raw).hexdigest() == expected["sha256"], f"SHA mismatch for {filename}"


def test_sanitization_audit_and_author_pov_hygiene() -> None:
    report = audit_repo(repo_root=REPO_ROOT)
    assert report["findings_count"] == 0, f"Sanitization findings: {report['findings']}"
    assert report["oversized_files"] == []
    assert report["forbidden_binaries"] == []
    assert report["status"] == "PASS"

    for rel in REQUIRED_FILES:
        if rel.endswith(".png") or rel == "tests/test_repo_integrity_and_sanitization.py":
            continue
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for pat in INTERNAL_JARGON_PATTERNS:
            assert not pat.search(text), f"Internal jargon pattern {pat.pattern!r} leaked in {rel}"


def test_chart_generation_smoke(tmp_path: Path) -> None:
    generated = generate_all_charts(data_dir=REPO_ROOT / "benchmarks" / "data", output_dir=tmp_path)
    assert len(generated) == 3
    for png in generated:
        assert png.is_file()
        raw = png.read_bytes()
        assert raw.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(raw) > 10_000
