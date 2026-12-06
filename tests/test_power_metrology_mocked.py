"""Portable mocked unit tests for AMDuProfCLI differential power and NVML sample buffers."""

from __future__ import annotations

import ctypes
from pathlib import Path
from types import SimpleNamespace
import pytest

from neuromorphic_cortex import power_metrology as pm


def test_amduprof_csv_parser_and_differential_power(tmp_path: Path) -> None:
    idle_csv = tmp_path / "idle.csv"
    idle_csv.write_text(
        "Profile Time,Core-0,Package-Power(W)\n"
        "0.01,10,20.0\n"
        "0.02,10,20.2\n"
        "0.03,10,19.8\n",
        encoding="utf-8",
    )
    active_csv = tmp_path / "active.csv"
    active_csv.write_text(
        "Profile Time,Core-0,Package-Power(W)\n"
        "0.01,50,22.0\n"
        "0.02,50,22.2\n"
        "0.03,50,21.8\n",
        encoding="utf-8",
    )

    idle_w = pm.parse_amduprof_power_csv(idle_csv)
    active_w = pm.parse_amduprof_power_csv(active_csv)
    assert len(idle_w) == 3 and len(active_w) == 3

    summary = pm.summarize_differential_power(
        backend="AMD_XDNA1_NPU",
        power_source="AMDuProfCLI_RAPL_SMU",
        idle_samples_w=idle_w,
        active_samples_w=active_w,
        duration_sec=30.0,
        sample_interval_ms=10.0,
        n_inferences=60000,
    )
    assert summary.p_idle_w == 20.0
    assert summary.p_total_w == 22.0
    assert summary.delta_p_w == 2.0
    # E_inf_active = (2.0 W * 30.0 s * 1000) / 60000 = 1.0 mJ
    assert summary.e_inf_active_mj == 1.0
    # E_inf_total = (22.0 W * 30.0 s * 1000) / 60000 = 11.0 mJ
    assert summary.e_inf_total_mj == 11.0


def test_steady_state_duration_and_interval_guards() -> None:
    mock = pm.MockPowerCollector(seed=1618)
    with pytest.raises(ValueError, match="duration_sec"):
        mock.measure_steady_state(
            backend="AMD_XDNA1_NPU",
            p_idle_w=20.0,
            delta_p_w=2.0,
            duration_sec=5.0,
            sample_interval_ms=10.0,
            n_inferences=1000,
        )
    with pytest.raises(ValueError, match="interval"):
        mock.measure_steady_state(
            backend="AMD_XDNA1_NPU",
            p_idle_w=20.0,
            delta_p_w=2.0,
            duration_sec=30.0,
            sample_interval_ms=2.0,
            n_inferences=1000,
        )


def test_amduprof_missing_tool_raises_in_live_collector(tmp_path: Path) -> None:
    collector = pm.AMDuProfPowerCollector(cli_path=tmp_path / "missing_AMDuProfCLI.exe")
    collector.cli_path = None
    with pytest.raises(pm.MetrologyToolUnavailableError):
        collector.measure_steady_state(
            work_fn=lambda: 1000,
            output_dir=tmp_path,
            duration_sec=30.0,
            sample_interval_ms=10.0,
        )


def test_nvml_ctypes_fallback_checks_return_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeNvmlLib:
        def __init__(self, fail_init: bool = False) -> None:
            self._fail_init = fail_init
            self.shutdown_called = False
            self.nvmlInit_v2 = SimpleNamespace(restype=None)
            self.nvmlShutdown = SimpleNamespace(restype=None)
            self.nvmlDeviceGetHandleByIndex_v2 = SimpleNamespace(argtypes=None, restype=None)
            self.nvmlDeviceGetSamples = SimpleNamespace(argtypes=None, restype=None)

            def _init() -> int:
                return 9 if self._fail_init else 0

            def _shutdown() -> int:
                self.shutdown_called = True
                return 0

            def _get_handle(_idx: object, handle_ptr: object) -> int:
                ctypes.cast(handle_ptr, ctypes.POINTER(ctypes.c_void_p))[0] = 0x1234
                return 0

            def _get_samples(_h: object, _t: object, _ts: object, _vt: object, cnt_ptr: object, buf: object) -> int:
                c_ptr = ctypes.cast(cnt_ptr, ctypes.POINTER(ctypes.c_uint))
                if buf is None:
                    c_ptr[0] = 2
                    return 0
                buf[0].sampleValue.uiVal = 45200
                buf[1].sampleValue.uiVal = 46800
                return 0

            self.nvmlInit_v2 = _init  # type: ignore[assignment]
            self.nvmlShutdown = _shutdown  # type: ignore[assignment]
            self.nvmlDeviceGetHandleByIndex_v2 = _get_handle  # type: ignore[assignment]
            self.nvmlDeviceGetSamples = _get_samples  # type: ignore[assignment]

    fake_ok = _FakeNvmlLib(fail_init=False)
    monkeypatch.setattr(pm.ctypes, "WinDLL", lambda _name: fake_ok, raising=False)
    samples = pm._read_nvml_power_samples_ctypes(device_index=0)
    assert samples == [45.2, 46.8]
    assert fake_ok.shutdown_called is True

    fake_bad = _FakeNvmlLib(fail_init=True)
    monkeypatch.setattr(pm.ctypes, "WinDLL", lambda _name: fake_bad, raising=False)
    with pytest.raises(RuntimeError, match="nvmlInit_v2"):
        pm._read_nvml_power_samples_ctypes(device_index=0)
