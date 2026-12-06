"""Steady-state differential power metrology for AMD XDNA 1 (AMDuProfCLI) and NVIDIA GPU (NVML)."""

from __future__ import annotations

import csv
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Callable, Dict, List, Optional, Sequence
import numpy as np

NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0

MIN_STEADY_STATE_SEC = 30.0
MIN_AMDU_PROF_INTERVAL_MS = 10.0
DEFAULT_NVML_SAMPLE_INTERVAL_MS = 20.0
NVML_SUCCESS = 0
NVML_SAMPLING_POWER_SAMPLES = 0


class MetrologyToolUnavailableError(RuntimeError):
    """Raised when live hardware metrology is requested but required OS tooling is missing."""


@dataclass(frozen=True)
class SteadyStatePowerSummary:
    """Validated steady-state differential power and energy profile."""

    backend: str
    power_source: str
    duration_sec: float
    sample_interval_ms: float
    sample_count: int
    p_idle_w: float
    p_total_w: float
    delta_p_w: float
    n_inferences: int
    e_inf_active_mj: float
    e_inf_total_mj: Optional[float]


def validate_steady_state_window(duration_sec: float, sample_interval_ms: float, *, min_interval_ms: float) -> None:
    """Enforce academic steady-state duration (>= 30 s) and minimum sampling interval guards."""
    if duration_sec < MIN_STEADY_STATE_SEC:
        raise ValueError(
            f"Steady-state measurement requires duration_sec >= {MIN_STEADY_STATE_SEC} s (got {duration_sec})"
        )
    if sample_interval_ms < min_interval_ms:
        raise ValueError(
            f"Sampling interval must be >= {min_interval_ms} ms (got {sample_interval_ms} ms)"
        )


def find_amduprof_cli() -> Optional[Path]:
    """Locate AMDuProfCLI via AMDU_PROF_CLI env var, PATH, or standard installation folders."""
    env_path = os.environ.get("AMDU_PROF_CLI")
    if env_path:
        candidate = Path(env_path)
        if candidate.is_file():
            return candidate
    which_hit = shutil.which("AMDuProfCLI") or shutil.which("AMDuProfCLI.exe")
    if which_hit:
        return Path(which_hit)
    for base_env in ("ProgramFiles", "ProgramFiles(x86)"):
        root = os.environ.get(base_env)
        if not root:
            continue
        amd_dir = Path(root) / "AMD"
        if amd_dir.is_dir():
            for hit in sorted(amd_dir.glob("AMDuProf*/bin/AMDuProfCLI*")):
                if hit.is_file():
                    return hit
    return None


def parse_amduprof_power_csv(csv_path: Path, *, power_column_hint: str = "package-power") -> List[float]:
    """Parse AMDuProfCLI timechart CSV samples into Watts."""
    samples: List[float] = []
    with Path(csv_path).open("r", encoding="utf-8", errors="replace", newline="") as fh:
        lines = fh.readlines()

    header_idx: Optional[int] = None
    for idx, line in enumerate(lines):
        low = line.lower()
        if "power" in low and ("," in line):
            header_idx = idx
            break
    if header_idx is None:
        raise ValueError(f"No AMDuProf power header row found in {csv_path}")

    reader = csv.DictReader(lines[header_idx:])
    if not reader.fieldnames:
        raise ValueError(f"Empty CSV header in {csv_path}")

    target_col = next(
        (col for col in reader.fieldnames if power_column_hint in col.lower()),
        next((col for col in reader.fieldnames if "power" in col.lower()), None),
    )
    if target_col is None:
        raise ValueError(f"Could not find power column in {reader.fieldnames}")

    for row in reader:
        raw_val = (row.get(target_col) or "").strip()
        if not raw_val:
            continue
        try:
            samples.append(float(raw_val))
        except ValueError:
            continue
    if not samples:
        raise ValueError(f"No numeric power samples parsed from {csv_path}")
    return samples


def summarize_differential_power(
    *,
    backend: str,
    power_source: str,
    idle_samples_w: Sequence[float],
    active_samples_w: Sequence[float],
    duration_sec: float,
    sample_interval_ms: float,
    n_inferences: int,
    min_interval_ms: float = MIN_AMDU_PROF_INTERVAL_MS,
) -> SteadyStatePowerSummary:
    """Compute differential active power Delta P = mean(active) - mean(idle) and E_inf (mJ)."""
    validate_steady_state_window(duration_sec, sample_interval_ms, min_interval_ms=min_interval_ms)
    if n_inferences <= 0:
        raise ValueError("n_inferences must be strictly positive")
    idle_arr = np.asarray(idle_samples_w, dtype=np.float64)
    active_arr = np.asarray(active_samples_w, dtype=np.float64)
    if idle_arr.size == 0 or active_arr.size == 0:
        raise ValueError("idle_samples_w and active_samples_w must both be non-empty")

    p_idle = float(np.mean(idle_arr))
    p_total = float(np.mean(active_arr))
    delta_p = max(0.0, p_total - p_idle)
    e_inf_active_mj = (delta_p * float(duration_sec) * 1000.0) / float(n_inferences)
    e_inf_total_mj = (p_total * float(duration_sec) * 1000.0) / float(n_inferences)

    return SteadyStatePowerSummary(
        backend=backend,
        power_source=power_source,
        duration_sec=float(duration_sec),
        sample_interval_ms=float(sample_interval_ms),
        sample_count=int(active_arr.size),
        p_idle_w=round(p_idle, 4),
        p_total_w=round(p_total, 4),
        delta_p_w=round(delta_p, 4),
        n_inferences=int(n_inferences),
        e_inf_active_mj=round(e_inf_active_mj, 6),
        e_inf_total_mj=round(e_inf_total_mj, 6),
    )


class _NvmlSampleValue(ctypes.Union):
    _fields_ = [
        ("dVal", ctypes.c_double),
        ("uiVal", ctypes.c_uint),
        ("ulVal", ctypes.c_ulong),
        ("ullVal", ctypes.c_ulonglong),
        ("sllVal", ctypes.c_longlong),
    ]


class _NvmlSample(ctypes.Structure):
    _fields_ = [
        ("timeStamp", ctypes.c_ulonglong),
        ("sampleValue", _NvmlSampleValue),
    ]


def _read_nvml_power_samples_ctypes(device_index: int = 0) -> List[float]:
    """Read NVML power samples (in Watts) via native nvml.dll with strict return-code checking."""
    nvml = ctypes.WinDLL("nvml.dll")
    nvml.nvmlInit_v2.restype = ctypes.c_int
    nvml.nvmlShutdown.restype = ctypes.c_int
    nvml.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
    nvml.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
    nvml.nvmlDeviceGetSamples.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_ulonglong,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint),
        ctypes.POINTER(_NvmlSample),
    ]
    nvml.nvmlDeviceGetSamples.restype = ctypes.c_int

    rc = nvml.nvmlInit_v2()
    if rc != NVML_SUCCESS:
        raise RuntimeError(f"nvmlInit_v2 failed with return code {rc}")
    try:
        handle = ctypes.c_void_p()
        rc = nvml.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(device_index), ctypes.byref(handle))
        if rc != NVML_SUCCESS:
            raise RuntimeError(f"nvmlDeviceGetHandleByIndex_v2({device_index}) failed with rc={rc}")

        val_type = ctypes.c_int(0)
        count = ctypes.c_uint(0)
        rc = nvml.nvmlDeviceGetSamples(
            handle,
            NVML_SAMPLING_POWER_SAMPLES,
            ctypes.c_ulonglong(0),
            ctypes.byref(val_type),
            ctypes.byref(count),
            None,
        )
        if rc != NVML_SUCCESS or count.value == 0:
            raise RuntimeError(f"nvmlDeviceGetSamples size probe failed (rc={rc}, count={count.value})")

        buf = (_NvmlSample * count.value)()
        rc = nvml.nvmlDeviceGetSamples(
            handle,
            NVML_SAMPLING_POWER_SAMPLES,
            ctypes.c_ulonglong(0),
            ctypes.byref(val_type),
            ctypes.byref(count),
            buf,
        )
        if rc != NVML_SUCCESS:
            raise RuntimeError(f"nvmlDeviceGetSamples read failed with rc={rc}")

        # NVML reports milliwatts as uiVal for NVML_SAMPLING_POWER_SAMPLES
        samples_w = [float(buf[i].sampleValue.uiVal) / 1000.0 for i in range(count.value)]
        return samples_w
    finally:
        shutdown_rc = nvml.nvmlShutdown()
        if shutdown_rc != NVML_SUCCESS:
            raise RuntimeError(f"nvmlShutdown failed with return code {shutdown_rc}")


def read_nvml_power_samples(device_index: int = 0) -> List[float]:
    """Read steady-state power samples (W) via pynvml or ctypes nvml.dll fallback."""
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            _val_type, raw_samples = pynvml.nvmlDeviceGetSamples(
                handle, pynvml.NVML_SAMPLING_POWER_SAMPLES, 0
            )
            return [float(s.sampleValue.uiVal) / 1000.0 for s in raw_samples]
        finally:
            pynvml.nvmlShutdown()
    except ImportError:
        return _read_nvml_power_samples_ctypes(device_index=device_index)


class AMDuProfPowerCollector:
    """Steady-state AMD XDNA 1 / Ryzen package differential power collector (interval >= 10 ms)."""

    def __init__(self, cli_path: Optional[Path] = None) -> None:
        self.cli_path = cli_path or find_amduprof_cli()

    def measure_steady_state(
        self,
        *,
        work_fn: Callable[[], int],
        output_dir: Path,
        duration_sec: float = 30.0,
        sample_interval_ms: float = 10.0,
        idle_samples_w: Optional[Sequence[float]] = None,
    ) -> SteadyStatePowerSummary:
        """Execute steady-state burst while capturing AMDuProfCLI RAPL/SMU package power."""
        validate_steady_state_window(
            duration_sec, sample_interval_ms, min_interval_ms=MIN_AMDU_PROF_INTERVAL_MS
        )
        if self.cli_path is None or not self.cli_path.is_file():
            raise MetrologyToolUnavailableError(
                "AMDuProfCLI not found; use MockPowerCollector in offline mode or install AMD uProf."
            )
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        idle_csv = output_dir / "amduprof_idle.csv"
        active_csv = output_dir / "amduprof_active.csv"

        kwargs: Dict[str, Any] = {"capture_output": True, "text": True, "shell": False, "timeout": int(duration_sec) + 60}
        if NO_WINDOW:
            kwargs["creationflags"] = NO_WINDOW

        if idle_samples_w is None:
            subprocess.run(
                [
                    str(self.cli_path),
                    "timechart",
                    "-e",
                    "power",
                    "-i",
                    str(int(sample_interval_ms)),
                    "-d",
                    str(int(duration_sec)),
                    "-o",
                    str(idle_csv),
                ],
                check=True,
                **kwargs,
            )
            parsed_idle = parse_amduprof_power_csv(idle_csv)
        else:
            parsed_idle = list(idle_samples_w)

        proc = subprocess.Popen(
            [
                str(self.cli_path),
                "timechart",
                "-e",
                "power",
                "-i",
                str(int(sample_interval_ms)),
                "-d",
                str(int(duration_sec)),
                "-o",
                str(active_csv),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=NO_WINDOW if NO_WINDOW else 0,
        )
        n_inf = work_fn()
        _out, err = proc.communicate(timeout=int(duration_sec) + 60)
        if proc.returncode != 0:
            raise RuntimeError(f"AMDuProfCLI failed ({proc.returncode}): {err}")
        parsed_active = parse_amduprof_power_csv(active_csv)

        return summarize_differential_power(
            backend="AMD_XDNA1_NPU",
            power_source="AMDuProfCLI_RAPL_SMU",
            idle_samples_w=parsed_idle,
            active_samples_w=parsed_active,
            duration_sec=duration_sec,
            sample_interval_ms=sample_interval_ms,
            n_inferences=n_inf,
            min_interval_ms=MIN_AMDU_PROF_INTERVAL_MS,
        )


class MockPowerCollector:
    """Deterministic portable power collector for offline/CI execution without NPU/GPU hardware."""

    def __init__(self, seed: int = 1618) -> None:
        self._rng = np.random.default_rng(seed)

    def measure_steady_state(
        self,
        *,
        backend: str,
        p_idle_w: float,
        delta_p_w: float,
        duration_sec: float = 30.0,
        sample_interval_ms: float = 10.0,
        n_inferences: int = 60000,
    ) -> SteadyStatePowerSummary:
        """Synthesize steady-state idle and active power buffers matching hardware characteristics."""
        validate_steady_state_window(duration_sec, sample_interval_ms, min_interval_ms=MIN_AMDU_PROF_INTERVAL_MS)
        count = max(10, int((duration_sec * 1000.0) / sample_interval_ms))
        idle = p_idle_w + self._rng.normal(0.0, 0.05, size=count)
        active = (p_idle_w + delta_p_w) + self._rng.normal(0.0, 0.05, size=count)
        return summarize_differential_power(
            backend=backend,
            power_source="SIMULATED_OFFLINE",
            idle_samples_w=idle.tolist(),
            active_samples_w=active.tolist(),
            duration_sec=duration_sec,
            sample_interval_ms=sample_interval_ms,
            n_inferences=n_inferences,
            min_interval_ms=MIN_AMDU_PROF_INTERVAL_MS,
        )
