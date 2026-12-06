# Event-Driven Neuromorphic Multi-Agent Lab

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Edge Reflex](https://img.shields.io/badge/XDNA_1_NPU-0.4372ms_p95-ED1C24)](./benchmarks/data/xdna1_reflex_metrics.json)
[![Local Cortex](https://img.shields.io/badge/RTX_3050_6GB-30.43_tok%2Fs-76B900)](./benchmarks/data/am5_ngl_sweep.csv)
[![Foundry](https://img.shields.io/badge/MI300X-1111.94_TFLOPS_FP8-6A1B9A)](./benchmarks/data/mi300x_training_and_hw_metrics.json)
[![Tests](https://img.shields.io/badge/Verification-pytest_offline-2EA44F)](./tests/test_repo_integrity_and_sanitization.py)

An empirical benchmark dataset, reproducibility plotting suite, and architectural companion documenting a **4-Tier Heterogeneous Event-Driven NPU Reflex + Hierarchical Multi-Agent Cortex** — coupling sub-millisecond edge telemetry screening on an `AMD Ryzen AI XDNA 1` NPU with consumer-GPU reasoning (`NVIDIA RTX 3050 6 GB`), ephemeral cloud evaluation (`Google Colab T4`), and datacenter post-training on `AMD Instinct MI300X` (`192 GB HBM3`).

> **Repository Scope Note:** Raw model weights (`.onnx`, `.gguf`) and host-specific deployment adapters live outside this public repository. This repository publishes the **standalone Python guardrail/receipt and XDNA 1 validation core (`src/neuromorphic_cortex/`), architectural specifications, verified empirical CSV/JSON telemetry datasets, `SHA-256` artifact checksums, IEEE-style `300 DPI` figure generators, and offline `pytest` verification suite**.  
> **Companion Low-Level Hardware Microbenchmark Repository:** For raw HIP C++ kernels, DirectML vs XDNA 1 vs AVX-512 microbenchmarks, Triton ROCm primitives, and `rocprofv2`/`rocprofv3` roofline studies, see [`Goldcode1618/amd-heterogeneous-ai-lab`](https://github.com/Goldcode1618/amd-heterogeneous-ai-lab).

---

## Executive Summary & Verified Key Metrics

| Compute Tier | Hardware & Runtime Stack | Workload / Role | Verified Empirical Metrics | Execution Profile |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1 — Event-Driven Edge Reflex** | AMD Ryzen 5 8600G **`XDNA 1` NPU** (`Ryzen AI 1.9.0`, `VitisAIExecutionProvider`, INT8 AIE2) | Pure-4D `Conv2d` temporal classifier (`[1, 24, 1, 30]` telemetry window) + cross-backend baseline (`test_model.onnx`) | `sentinel_v2`: **`0.3612 ms`** p50 / **`0.4372 ms`** p95, **`1.0000`** Teacher & Student Macro-F1, `0.0000` high-RAM FP, `cos = 0.999858`; baseline: **`343.78 inf/s`** (`2.864 ms` p50) | Always-On Local Edge |
| **Tier 2 — Local Reasoning & Voice Cortex** | NVIDIA GeForce **RTX 3050 (`6 GB` VRAM)** + Zen 4 Host (`llama.cpp`, `-ngl 37 -t 6 -ctk q8_0 -ctv q8_0 -fa on -c 4096`) | Fine-tuned Gen-2 `Qwen/Qwen3-8B` (`Q4_K_M`, `4.68 GiB`) behind deterministic action schemas & SHA-256 tool receipts | **`30.43 tok/s`** steady decode, **`323.21 ms`** TTFT p50 (`357.88 ms` p95), `777.86 tok/s` prompt, `100.0%` JSON schema, `1.11–7.05 ms` voice barge-in | Local Workstation (Zero Cloud Cost) |
| **Tier 3 — Ephemeral Cloud Evaluation & Merge** | Google Colab `T4` / `High-RAM CPU` (Jupyter `--transport exec` + SQLite WAL checkpoint) | Multi-model bake-off (`24`-turn SysOps Track A + SecOps Track B suite) & sequential BF16-to-`Q4_K_M` assembly | Winner `Qwen/Qwen3-8B`: `100.0%` JSON, `0.0%` guardrail violations, `1.0000` SysOps F1, `0.9417` SecOps score (`742.91 ms` TTFT p50, `25.73 tok/s`) | Ephemeral Cloud Batch |
| **Tier 4 — Datacenter Alignment Foundry** | AMD Instinct **MI300X (`192 GB` HBM3, CDNA 3)** (`ROCm`, `torch+rocm`, `trl` SFT + Calibrated DPO) | Hardware microbenchmarks (`FP8`/`BF16`/HBM3) + `Gen-2` alignment (`3,600` SFT + `1,050` DPO, `495` SFT + `14` DPO steps) | **`1,111.94 TFLOPS`** FP8 GEMM, **`3,929.20 GB/s`** HBM3 D2D, Calibrated DPO runtime **`74.13 s`** (`margins = 3.20–5.08`), Gen-2 Core-24 SysOps F1 `0.7500 -> 0.8750`, **`0.00%`** guardrail violations | On-Demand Foundry (Decommissioned Post-Run) |

---

## 4-Tier Architecture Flow

```mermaid
flowchart TD
    S["Host & Security Telemetry Stream (24-Feature Window)"] --> NPU["Tier 1: XDNA 1 NPU Reflex (< 0.5 ms INT8)"]
    NPU -->|"Normal State (Class 0) -> Zero Wakeup"| IDLE["Cache Non-Blocking Snapshot (< 0.05 ms)"]
    NPU -->|"Anomaly Trigger (Classes 1..8)"| RTR["3-Layer Hybrid Router (Pre-Flight Admission)"]
    RTR -->|"Default Local Path + Redaction Safe"| GPU["Tier 2: Local RTX 3050 Cortex (30.43 tok/s Q4_K_M)"]
    RTR -->|"Explicit Cloud Escalation (Redacted Payload)"| COLAB["Tier 3: Ephemeral Colab GPU (--transport exec)"]
    GPU --> KRN["Deterministic Guardrail Kernel + 12-Tool Registry"]
    COLAB --> KRN
    KRN -->|"Read-Only Auto-Allow / Mutating Human Approval"| RCPT["SHA-256 Sealed Execution Receipt"]
    FOUNDRY["Tier 4: MI300X HBM3 Foundry (SFT + Calibrated DPO)"] -->|"Quantized Weights & XINT8 ONNX"| NPU
    FOUNDRY -->|"Sequential BF16->Q4_K_M Model"| GPU
```

---

## Key Empirical Figures

### 1. Consumer 6 GB VRAM Offload Cliff (`RTX 3050`, `-ngl 16 -> 37`)
Moving the remaining 5 transformer layers onto VRAM (`-ngl 32 -> 37`) eliminates PCIe CPU-GPU split stalls and yields a `37x` steady decode speedup (`0.82 -> 30.43 tok/s`, `323.21 ms` TTFT p50) within `5,792 MiB` VRAM.

![RTX 3050 6 GB Offload Cliff Curve](./figures/fig1_am5_ngl_throughput_curve.png)

### 2. Edge NPU vs iGPU / CPU Latency & Temporal Reflex Distillation
Panel `(a)` isolates identical single-batch dispatch across `XDNA 1`, `RDNA 3` (`DirectML`), and `Zen 4` (`AVX-512`), while Panel `(b)` compares Pure-4D `Conv2d` `XINT8` temporal reflex candidates (`0.4372 ms` p95, `1.00` Macro-F1).

![Edge Backend Latency and Temporal Reflex Comparison](./figures/fig2_npu_vs_cpu_igpu_latency.png)

### 3. Alignment Generations & Calibrated DPO Margin Stability on `MI300X`
Truncating DPO to a calibrated `14`-step horizon (`74.13 s`, `beta = 0.35`, `lr = 5e-6`) confines `rewards/margins` to `3.20–5.08` instead of the over-polarized `24.85` peak, restoring SysOps Track A Macro-F1 from `0.750` to `0.875`.

![MI300X Alignment Progression and DPO Calibration](./figures/fig3_gen_evolution_and_dpo_calibration.png)

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| [`src/neuromorphic_cortex/contracts.py`](./src/neuromorphic_cortex/contracts.py) | Standalone Pydantic telemetry/action contracts, compute FSM enums, and canonical `SHA-256` hashing. |
| [`src/neuromorphic_cortex/guardrail_kernel.py`](./src/neuromorphic_cortex/guardrail_kernel.py) | Deterministic `UnifiedGuardrailKernel`, protected-process shield, argument taint checks, and 12-tool canonical registry. |
| [`src/neuromorphic_cortex/mcp_executor.py`](./src/neuromorphic_cortex/mcp_executor.py) | Read-only vs. mutating 3-way approval executor emitting tamper-evident `SHA-256` `McpExecutionReceipt` records. |
| [`src/neuromorphic_cortex/xdna1_validator.py`](./src/neuromorphic_cortex/xdna1_validator.py) | Standalone ONNX Runtime `VitisAIExecutionProvider` (`XDNA 1`) vs. CPU validator, DPU subgraph inspector, and strict latency/cosine gates. |
| [`src/neuromorphic_cortex/power_metrology.py`](./src/neuromorphic_cortex/power_metrology.py) | Steady-state differential power collectors (`AMDuProfCLI` $\Delta P_{\text{NPU}}$ & NVML `nvmlDeviceGetSamples` via `pynvml`/`nvml.dll`) plus offline mock mode. |
| [`src/neuromorphic_cortex/metrics_and_vuspr.py`](./src/neuromorphic_cortex/metrics_and_vuspr.py) | Vectorized `VUS-PR`, `p50/p95/p99`, $J_{99-50}$, steady-state $E_{\text{inf}}$, $\text{EDP}$, `WUR_1`/`WUR_2`/`FWPH`/`FNR`, and breakeven $\text{WUR}^*$. |
| [`src/neuromorphic_cortex/audit_ledger.py`](./src/neuromorphic_cortex/audit_ledger.py) | Hash-chained `MerkleAuditLedger`, `PVR`/`HAR`/`FPBR`/`human_approval_gate_coverage`/$\Delta L_{\text{crypto}}$, and 4-class tamper-injection suite. |
| [`src/neuromorphic_cortex/benchmark_harness.py`](./src/neuromorphic_cortex/benchmark_harness.py) | Identical-trace `B1–B4` benchmark harness (`20,677` `[30, 24]` windows + `TSB-AD`/`SMD`/`SWaT` adapters). |
| [`scripts/run_b1_b4_benchmark.py`](./scripts/run_b1_b4_benchmark.py) | Reproducible CLI entrypoint running `B1–B4`, power metrology, `VUS-PR`, and 4-class tamper checks (`--mode mock|live`). |
| [`docs/ARCHITECTURE_4TIER_HETEROGENEOUS.md`](./docs/ARCHITECTURE_4TIER_HETEROGENEOUS.md) | System design for the 4-tier reflex-to-cortex pipeline, deterministic guardrail policy, payload redaction boundary, and SHA-256 tool receipts. |
| [`docs/EXPERIMENTAL_FINDINGS_AND_LESSONS.md`](./docs/EXPERIMENTAL_FINDINGS_AND_LESSONS.md) | Four empirical findings: `Conv1d` to Pure-4D `Conv2d` XINT8, class-weighted distillation (`0.1020 -> 1.0000` F1), calibrated DPO (`24.85 -> 3.20–5.08`), and the `-ngl 16 -> 37` VRAM offload cliff (`0.82 -> 30.43 tok/s`). |
| [`docs/REPRODUCIBILITY_AND_HARDWARE_SPEC.md`](./docs/REPRODUCIBILITY_AND_HARDWARE_SPEC.md) | Hardware, driver, and runtime matrix across all four tiers alongside offline reproduction steps. |
| [`benchmarks/data/`](./benchmarks/data/) | Verified CSV & JSON datasets extracted from experimental runs (`xdna1_reflex_metrics.json`, `am5_ngl_sweep.csv`, `colab_gbench03_matrix.csv`, `mi300x_training_and_hw_metrics.json`, `artifact_sha256_manifest.json`). |
| [`figures/`](./figures/) | Three IEEE-style `300 DPI` publication figures generated deterministically from `benchmarks/data/`. |
| [`scripts/generate_benchmark_charts.py`](./scripts/generate_benchmark_charts.py) | Reproducible `matplotlib` script rendering all 3 publication charts (`--output-dir` supported). |
| [`scripts/audit_public_sanitization.py`](./scripts/audit_public_sanitization.py) | Repository hygiene checker verifying absence of local filesystem paths, emails, secrets, oversized files (`<= 10 MB`), and forbidden binary extensions. |
| [`tests/`](./tests/) | Offline `pytest` suite covering deterministic guardrails, `SHA-256` receipt sealing, mocked XDNA 1 validation, dataset parity, sanitization, and figure rendering. |

---

## Quickstart: Run Deterministic Guardrail & SHA-256 Receipt Verification

```bash
pip install -e ".[dev]"
python -m neuromorphic_cortex.mcp_executor
python scripts/run_b1_b4_benchmark.py --mode mock --output-json .tmp/b1_b4_smoke.json
pytest
```

## Full Benchmark Reproduction & Hygiene Audit

```bash
# Regenerate all 300-DPI benchmark figures from CSV/JSON data
python scripts/generate_benchmark_charts.py --output-dir figures

# Verify repository hygiene, dataset parity, guardrails, and figure rendering
python scripts/audit_public_sanitization.py
pytest -v
```

---

## Citation & License

If you build upon this architecture or benchmark dataset, please cite [`CITATION.cff`](./CITATION.cff):

```bibtex
@software{wibisono2026eventdriven_neuromorphic,
  author       = {Wibisono, Ahmad Rifa'i},
  title        = {Event-Driven Neuromorphic Reflex and Hierarchical Multi-Agent Cortex Across Four Heterogeneous Compute Tiers},
  year         = {2026},
  url          = {https://github.com/Goldcode1618/event-driven-neuromorphic-multiagent-lab},
  license      = {Apache-2.0}
}
```

Licensed under the [Apache License 2.0](./LICENSE) (see [NOTICE](./NOTICE)).
