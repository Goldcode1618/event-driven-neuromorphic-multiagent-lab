"""Standalone read-only validator for INT8 ONNX models targeting AMD Ryzen AI XDNA 1 NPUs."""

from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0


def _discover_ryzen_ai_roots() -> Tuple[Path, ...]:
    """Resolve Ryzen AI installation roots from RYZEN_AI_ROOT env var or standard locations."""
    candidates: List[Path] = []
    env_root = os.environ.get("RYZEN_AI_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    program_files = os.environ.get("ProgramFiles")
    if program_files:
        base = Path(program_files) / "RyzenAI"
        for sub in ("1.9.0/1.9.0", "1.9.0", "ryzen-ai-1.9.0", "1.7.1"):
            candidates.append(base / sub)
    return tuple(candidates)


def find_ryzen_ai_xclbin() -> Optional[Path]:
    """Locate Phoenix/Hawk Point XDNA 1 xclbin in configured Ryzen AI directories."""
    for root in _discover_ryzen_ai_roots():
        for rel in (
            Path("voe-4.0-win_amd64/xclbins/phoenix/4x4.xclbin"),
            Path("voe-4.0-win_amd64/xclbins/phoenix/1x4.xclbin"),
        ):
            candidate = root / rel
            if candidate.is_file():
                return candidate
    return None


def find_vaip_config() -> Optional[Path]:
    """Locate Ryzen AI vaip_config.json if available on the host."""
    for root in _discover_ryzen_ai_roots():
        for rel in (
            Path("voe-4.0-win_amd64/vaip_config.json"),
            Path("Lib/site-packages/misc/vaip_config.json"),
        ):
            candidate = root / rel
            if candidate.is_file():
                return candidate
    return None


def _percentile(samples: List[float], pct: float) -> float:
    ordered = sorted(samples)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def _cosine_similarity(a: Any, b: Any) -> float:
    import numpy as np

    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 1.0 if float(np.max(np.abs(va - vb))) == 0.0 else 0.0
    return float(np.dot(va, vb) / denom)


def inspect_optimized_onnx_nodes(optimized_onnx_path: Path) -> Dict[str, Any]:
    """Inspect an optimized ONNX graph to count DPU-offloaded vs CPU-fallback nodes."""
    import onnx

    model = onnx.load(str(optimized_onnx_path))
    op_counts: Dict[str, int] = {}
    dpu_nodes = 0
    cpu_nodes = 0
    dpu_markers = ("vitisai", "dpu", "epcontext", "vaip", "com.xilinx", "ryzenai", "aie")

    for node in model.graph.node:
        op_key = f"{node.domain or 'ai.onnx'}:{node.op_type}"
        op_counts[op_key] = op_counts.get(op_key, 0) + 1
        combined = f"{node.domain} {node.op_type} {node.name}".lower()
        if any(marker in combined for marker in dpu_markers):
            dpu_nodes += 1
        else:
            cpu_nodes += 1

    total = len(model.graph.node)
    return {
        "total_optimized_nodes": total,
        "dpu_offloaded_nodes": dpu_nodes,
        "cpu_fallback_nodes": cpu_nodes,
        "dpu_offload_ratio": round(dpu_nodes / max(1, total), 4),
        "op_types_breakdown": op_counts,
    }


def validate_onnx_in_current_process(
    onnx_path: Path,
    cache_dir: Path,
    *,
    warmup_runs: int = 10,
    bench_runs: int = 100,
    seed: int = 1618,
    cache_key: Optional[str] = None,
    compare_with_fp32_onnx: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run read-only ONNX validation comparing VitisAIExecutionProvider vs CPUExecutionProvider."""
    onnx_path = Path(onnx_path)
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    try:
        import numpy as np
        import onnx
        import onnxruntime as ort
    except ImportError as exc:
        return {
            "onnx_path": str(onnx_path),
            "onnx_bytes": onnx_path.stat().st_size,
            "status": "SKIPPED_MISSING_ONNX_DEPS",
            "missing_dependency": str(exc),
            "dpu_offloaded_nodes": 0,
            "silent_cpu_fallback_detected": True,
        }

    os.environ.setdefault("GLOG_minloglevel", "2")
    cache_dir = Path(cache_dir)
    resolved_cache_key = cache_key or f"xdna1_{onnx_path.stem}"
    vaip_cache = cache_dir / "vaip_cache" / resolved_cache_key
    vaip_cache.mkdir(parents=True, exist_ok=True)
    ctx_model_path = vaip_cache / f"{resolved_cache_key}_vaip_ep_context.onnx"
    opt_model_path = vaip_cache / f"{resolved_cache_key}_vaip_optimized.onnx"
    for p in (ctx_model_path, opt_model_path):
        if p.exists():
            p.unlink()

    raw_model = onnx.load(str(onnx_path))
    raw_node_count = len(raw_model.graph.node)

    providers_avail = ort.get_available_providers()
    has_vitis = "VitisAIExecutionProvider" in providers_avail
    xclbin_path = find_ryzen_ai_xclbin()
    vaip_config_path = find_vaip_config()

    cpu_opts = ort.SessionOptions()
    cpu_opts.intra_op_num_threads = 2
    cpu_opts.inter_op_num_threads = 1
    cpu_opts.log_severity_level = 3
    cpu_sess = ort.InferenceSession(
        str(onnx_path),
        sess_options=cpu_opts,
        providers=["CPUExecutionProvider"],
    )
    in_meta = cpu_sess.get_inputs()[0]
    shape = [dim if isinstance(dim, int) and dim > 0 else 1 for dim in in_meta.shape]
    rng = np.random.default_rng(seed)
    sample_input = rng.normal(0.0, 1.0, size=shape).astype(np.float32)

    cpu_lat_ms: List[float] = []
    cpu_outputs: List[Any] = []
    for _ in range(max(1, warmup_runs)):
        _ = cpu_sess.run(None, {in_meta.name: sample_input})
    for _ in range(max(1, bench_runs)):
        t0 = time.perf_counter()
        cpu_outputs = cpu_sess.run(None, {in_meta.name: sample_input})
        cpu_lat_ms.append((time.perf_counter() - t0) * 1000.0)

    fp32_outputs: Optional[List[Any]] = None
    fp32_path_obj = Path(compare_with_fp32_onnx) if compare_with_fp32_onnx else None
    if fp32_path_obj is not None and fp32_path_obj.is_file():
        fp32_sess = ort.InferenceSession(
            str(fp32_path_obj),
            sess_options=cpu_opts,
            providers=["CPUExecutionProvider"],
        )
        fp32_in = fp32_sess.get_inputs()[0].name
        fp32_outputs = fp32_sess.run(None, {fp32_in: sample_input})

    result: Dict[str, Any] = {
        "onnx_path": str(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size,
        "raw_graph_nodes": raw_node_count,
        "ort_version": ort.__version__,
        "available_providers": providers_avail,
        "has_vitis_ai_ep": has_vitis,
        "xclbin_path": str(xclbin_path) if xclbin_path else None,
        "cache_key": resolved_cache_key,
        "input_name": in_meta.name,
        "input_shape": shape,
        "cpu_p50_ms": round(statistics.median(cpu_lat_ms), 4),
        "cpu_p95_ms": round(_percentile(cpu_lat_ms, 95.0), 4),
    }
    if fp32_outputs is not None:
        cpu_vs_fp32_diffs = [
            float(np.max(np.abs(np.asarray(c).reshape(-1) - np.asarray(f).reshape(-1))))
            for c, f in zip(cpu_outputs, fp32_outputs)
        ]
        cpu_vs_fp32_cos = [_cosine_similarity(c, f) for c, f in zip(cpu_outputs, fp32_outputs)]
        result["cpu_int8_vs_fp32_max_abs_diff"] = round(max(cpu_vs_fp32_diffs), 6)
        result["cpu_int8_vs_fp32_min_cosine_similarity"] = round(min(cpu_vs_fp32_cos), 6)

    if not has_vitis:
        result.update(
            {
                "status": "SKIPPED_NO_VITIS_EP",
                "dpu_offloaded_nodes": 0,
                "cpu_fallback_nodes": raw_node_count,
                "dpu_offload_ratio": 0.0,
                "silent_cpu_fallback_detected": True,
            }
        )
        return result

    vaip_opts_dict: Dict[str, Any] = {
        "target": "X1",
        "xlnx_enable_py3_round": 0,
        "cache_dir": str(vaip_cache),
        "cache_key": resolved_cache_key,
    }
    if vaip_config_path is not None:
        vaip_opts_dict["config_file"] = str(vaip_config_path)
    if xclbin_path is not None:
        vaip_opts_dict["xclbin"] = str(xclbin_path)

    npu_opts = ort.SessionOptions()
    npu_opts.intra_op_num_threads = 2
    npu_opts.inter_op_num_threads = 1
    npu_opts.log_severity_level = 3
    npu_opts.add_session_config_entry("ep.context_enable", "1")
    npu_opts.add_session_config_entry("ep.context_file_path", str(ctx_model_path))

    npu_sess = ort.InferenceSession(
        str(onnx_path),
        sess_options=npu_opts,
        providers=["VitisAIExecutionProvider", "CPUExecutionProvider"],
        provider_options=[vaip_opts_dict, {}],
    )

    npu_lat_ms: List[float] = []
    npu_outputs: List[Any] = []
    for _ in range(max(1, warmup_runs)):
        _ = npu_sess.run(None, {in_meta.name: sample_input})
    for _ in range(max(1, bench_runs)):
        t0 = time.perf_counter()
        npu_outputs = npu_sess.run(None, {in_meta.name: sample_input})
        npu_lat_ms.append((time.perf_counter() - t0) * 1000.0)

    max_abs_diffs = [
        float(np.max(np.abs(np.asarray(n) - np.asarray(c))))
        for n, c in zip(npu_outputs, cpu_outputs)
    ]
    cos_sims = [_cosine_similarity(n, c) for n, c in zip(npu_outputs, cpu_outputs)]

    if ctx_model_path.is_file():
        partition_info = inspect_optimized_onnx_nodes(ctx_model_path)
        partition_info["ep_context_model_path"] = str(ctx_model_path)
    else:
        fb_opts = ort.SessionOptions()
        fb_opts.intra_op_num_threads = 2
        fb_opts.inter_op_num_threads = 1
        fb_opts.log_severity_level = 3
        fb_opts.optimized_model_filepath = str(opt_model_path)
        try:
            _ = ort.InferenceSession(
                str(onnx_path),
                sess_options=fb_opts,
                providers=["VitisAIExecutionProvider", "CPUExecutionProvider"],
                provider_options=[vaip_opts_dict, {}],
            )
        except Exception:
            pass
        partition_info = (
            inspect_optimized_onnx_nodes(opt_model_path)
            if opt_model_path.is_file()
            else {
                "total_optimized_nodes": raw_node_count,
                "dpu_offloaded_nodes": 0,
                "cpu_fallback_nodes": raw_node_count,
                "dpu_offload_ratio": 0.0,
                "op_types_breakdown": {},
            }
        )

    dpu_count = int(partition_info["dpu_offloaded_nodes"])
    silent_fallback = dpu_count == 0

    result.update(
        {
            "status": "PASS_DPU_ACTIVE" if not silent_fallback else "PASS_WITH_CPU_FALLBACK",
            "session_providers": npu_sess.get_providers(),
            "vaip_options": vaip_opts_dict,
            "npu_p50_ms": round(statistics.median(npu_lat_ms), 4),
            "npu_p95_ms": round(_percentile(npu_lat_ms, 95.0), 4),
            "npu_mean_ms": round(statistics.mean(npu_lat_ms), 4),
            "max_abs_diff": round(max(max_abs_diffs), 6),
            "min_cosine_similarity": round(min(cos_sims), 6),
            "per_output_max_abs_diff": [round(d, 6) for d in max_abs_diffs],
            "per_output_cosine_similarity": [round(s, 6) for s in cos_sims],
            "silent_cpu_fallback_detected": silent_fallback,
            **partition_info,
        }
    )
    if fp32_outputs is not None:
        fp32_diffs = [
            float(np.max(np.abs(np.asarray(n).reshape(-1) - np.asarray(f).reshape(-1))))
            for n, f in zip(npu_outputs, fp32_outputs)
        ]
        fp32_cos = [_cosine_similarity(n, f) for n, f in zip(npu_outputs, fp32_outputs)]
        result["fp32_onnx_path"] = str(fp32_path_obj)
        result["fp32_max_abs_diff"] = round(max(fp32_diffs), 6)
        result["fp32_min_cosine_similarity"] = round(min(fp32_cos), 6)
        result["fp32_per_output_cosine_similarity"] = [round(s, 6) for s in fp32_cos]
    return result


def run_xdna1_validation_subprocess(
    onnx_path: Path,
    *,
    ryzen_python: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    cache_key: Optional[str] = None,
    compare_with_fp32_onnx: Optional[Path] = None,
    warmup_runs: int = 10,
    bench_runs: int = 100,
) -> Dict[str, Any]:
    """Run XDNA 1 validation in-process or via an optional isolated Ryzen AI Python interpreter."""
    target_onnx = Path(onnx_path)
    resolved_cache = (
        Path(cache_dir)
        if cache_dir
        else Path(__file__).resolve().parents[2] / ".tmp" / "cache" / "xdna1_validation"
    )
    resolved_cache.mkdir(parents=True, exist_ok=True)
    fp32_arg = str(compare_with_fp32_onnx) if compare_with_fp32_onnx else None

    env_python = ryzen_python or (
        Path(os.environ["RYZEN_AI_PYTHON"]) if os.environ.get("RYZEN_AI_PYTHON") else None
    )
    if env_python is None or not env_python.is_file() or Path(sys.executable).resolve() == env_python.resolve():
        return validate_onnx_in_current_process(
            target_onnx,
            resolved_cache,
            warmup_runs=warmup_runs,
            bench_runs=bench_runs,
            cache_key=cache_key,
            compare_with_fp32_onnx=Path(fp32_arg) if fp32_arg else None,
        )

    src_root = str(Path(__file__).resolve().parents[1])
    inline = (
        "import json, sys; "
        f"sys.path.insert(0, {src_root!r}); "
        "from pathlib import Path; "
        "from neuromorphic_cortex.xdna1_validator import validate_onnx_in_current_process; "
        f"fp32_p = Path({fp32_arg!r}) if {fp32_arg is not None!r} else None; "
        f"res = validate_onnx_in_current_process({str(target_onnx)!r}, {str(resolved_cache)!r}, "
        f"warmup_runs={int(warmup_runs)}, bench_runs={int(bench_runs)}, "
        f"cache_key={cache_key!r}, compare_with_fp32_onnx=fp32_p); "
        "print(json.dumps(res))"
    )
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    env.setdefault("GLOG_minloglevel", "2")

    kwargs: Dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "shell": False,
        "timeout": 120,
        "env": env,
    }
    if NO_WINDOW:
        kwargs["creationflags"] = NO_WINDOW

    proc = subprocess.run([str(env_python), "-c", inline], **kwargs)
    if proc.returncode != 0:
        raise RuntimeError(
            f"RyzenAI XDNA 1 subprocess failed ({proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            return json.loads(ln)
    raise RuntimeError(f"Unexpected XDNA 1 validator output: {proc.stdout}")


def evaluate_xdna1_strict_gates(
    result: Dict[str, Any],
    *,
    min_cosine_similarity: float = 0.999,
    max_p95_ms: float = 2.0,
) -> Tuple[bool, List[str]]:
    """Enforce strict anti-CPU-fallback, cosine similarity, and NPU p95 latency gates."""
    failures: List[str] = []
    if result.get("status") != "PASS_DPU_ACTIVE":
        failures.append(f"status={result.get('status')!r} != 'PASS_DPU_ACTIVE'")
    if int(result.get("dpu_offloaded_nodes", 0) or 0) <= 0:
        failures.append("dpu_offloaded_nodes <= 0")
    if bool(result.get("silent_cpu_fallback_detected", True)):
        failures.append("silent_cpu_fallback_detected is True")
    min_cos = float(result.get("min_cosine_similarity", 0.0) or 0.0)
    if min_cos < float(min_cosine_similarity):
        failures.append(f"min_cosine_similarity={min_cos} < {min_cosine_similarity}")
    p95 = float(result.get("npu_p95_ms", 999.0) or 999.0)
    if p95 > float(max_p95_ms):
        failures.append(f"npu_p95_ms={p95} > {max_p95_ms}")
    return len(failures) == 0, failures


def _cli_main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Validate an INT8 ONNX model on Ryzen AI XDNA 1 NPU.")
    parser.add_argument("--onnx", type=Path, required=True, help="Path to INT8 ONNX file.")
    parser.add_argument("--fp32-onnx", type=Path, default=None, help="Optional FP32 ONNX baseline path.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional VAIP cache directory.")
    parser.add_argument("--cache-key", type=str, default=None, help="Per-slot VAIP cache key.")
    parser.add_argument("--warmup-runs", type=int, default=10)
    parser.add_argument("--bench-runs", type=int, default=100)
    parser.add_argument("--min-cos", type=float, default=0.999)
    parser.add_argument("--max-p95-ms", type=float, default=2.0)
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if strict DPU gates fail.")
    args = parser.parse_args()

    res = run_xdna1_validation_subprocess(
        onnx_path=args.onnx,
        cache_dir=args.cache_dir,
        cache_key=args.cache_key,
        compare_with_fp32_onnx=args.fp32_onnx,
        warmup_runs=args.warmup_runs,
        bench_runs=args.bench_runs,
    )
    passed, failures = evaluate_xdna1_strict_gates(
        res,
        min_cosine_similarity=args.min_cos,
        max_p95_ms=args.max_p95_ms,
    )
    res["strict_gates_passed"] = passed
    res["strict_gate_failures"] = failures
    print(json.dumps(res, indent=2))
    if args.strict and not passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
