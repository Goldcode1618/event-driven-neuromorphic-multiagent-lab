"""Portable unit tests for XDNA 1 ONNX validation, strict DPU gates, and fallback handling."""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from neuromorphic_cortex.xdna1_validator import (
    _cosine_similarity,
    _percentile,
    evaluate_xdna1_strict_gates,
    inspect_optimized_onnx_nodes,
    run_xdna1_validation_subprocess,
    validate_onnx_in_current_process,
)


def test_cosine_similarity_and_percentile_metrics() -> None:
    assert abs(_cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) - 1.0) < 1e-9
    assert abs(_cosine_similarity([1.0, 0.0], [0.0, 1.0])) < 1e-9
    assert abs(_cosine_similarity([0.0, 0.0], [0.0, 0.0]) - 1.0) < 1e-9

    assert _percentile([10.0], 95.0) == 10.0
    assert abs(_percentile([1.0, 2.0, 3.0, 4.0], 50.0) - 2.5) < 1e-9


def test_strict_gates_enforce_dpu_offload_cosine_and_latency() -> None:
    ok_res = {
        "status": "PASS_DPU_ACTIVE",
        "dpu_offloaded_nodes": 1,
        "silent_cpu_fallback_detected": False,
        "min_cosine_similarity": 0.999858,
        "npu_p95_ms": 0.4372,
    }
    passed, failures = evaluate_xdna1_strict_gates(ok_res)
    assert passed is True
    assert failures == []

    bad_res = {
        "status": "PASS_WITH_CPU_FALLBACK",
        "dpu_offloaded_nodes": 0,
        "silent_cpu_fallback_detected": True,
        "min_cosine_similarity": 0.985,
        "npu_p95_ms": 3.5,
    }
    passed_bad, failures_bad = evaluate_xdna1_strict_gates(bad_res)
    assert passed_bad is False
    assert len(failures_bad) == 5


def test_validate_onnx_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        validate_onnx_in_current_process(tmp_path / "missing.onnx", tmp_path)


def test_validate_onnx_handles_missing_onnxruntime_gracefully(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy_onnx = tmp_path / "dummy_sentinel.onnx"
    dummy_onnx.write_bytes(b"mock-onnx-header")

    real_import = builtins.__import__

    def _mock_import(name: str, *args: object, **kwargs: object) -> object:
        if name in {"onnx", "onnxruntime"}:
            raise ImportError(f"Mocked missing package: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _mock_import)
    res = validate_onnx_in_current_process(dummy_onnx, tmp_path / "cache")
    assert res["status"] == "SKIPPED_MISSING_ONNX_DEPS"
    assert res["dpu_offloaded_nodes"] == 0
    assert res["silent_cpu_fallback_detected"] is True

    passed, failures = evaluate_xdna1_strict_gates(res)
    assert passed is False
    assert any("SKIPPED_MISSING_ONNX_DEPS" in f for f in failures)


def test_inspect_optimized_nodes_and_cpu_fallback_mocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy_onnx = tmp_path / "student_sentinel_int8.onnx"
    dummy_onnx.write_bytes(b"mock-onnx-payload")

    mock_nodes = [
        SimpleNamespace(domain="com.xilinx", op_type="DPUKernel", name="vitisai_dpu_0"),
        SimpleNamespace(domain="ai.onnx", op_type="Sigmoid", name="tail_sigmoid"),
    ]
    fake_onnx = SimpleNamespace(
        load=lambda _path: SimpleNamespace(graph=SimpleNamespace(node=mock_nodes))
    )

    class _FakeSession:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="input", shape=[1, 24, 1, 30])]

        def run(self, _outputs: object, _inputs: object) -> list[list[float]]:
            return [[0.9, 0.1]]

    fake_ort = SimpleNamespace(
        __version__="1.30.0-mock",
        get_available_providers=lambda: ["CPUExecutionProvider"],
        SessionOptions=lambda: SimpleNamespace(),
        InferenceSession=_FakeSession,
    )

    monkeypatch.setitem(sys.modules, "onnx", fake_onnx)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    partition = inspect_optimized_onnx_nodes(dummy_onnx)
    assert partition["total_optimized_nodes"] == 2
    assert partition["dpu_offloaded_nodes"] == 1
    assert partition["cpu_fallback_nodes"] == 1

    res = run_xdna1_validation_subprocess(
        dummy_onnx,
        cache_dir=tmp_path / "cache",
        warmup_runs=1,
        bench_runs=3,
    )
    assert res["status"] == "SKIPPED_NO_VITIS_EP"
    assert res["input_shape"] == [1, 24, 1, 30]
    assert res["silent_cpu_fallback_detected"] is True
    assert json.loads(json.dumps(res))["cache_key"] == "xdna1_student_sentinel_int8"
