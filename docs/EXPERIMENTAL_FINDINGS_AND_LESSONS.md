# Experimental Findings & Engineering Lessons

This document summarizes four high-leverage empirical findings observed across hardware profiling, NPU graph compilation, alignment training, and consumer-GPU inference tuning.

---

## 1. XDNA 1 NPU Compilation: `Conv1d` Silent CPU Fallback to Pure-4D `Conv2d` XINT8 (`43.7x` vs Unweighted)

- **Symptom Observed:** Initial deployment of a quantized 1D CNN (`Conv1d` + `AvgPool1d` + `uint8` asymmetric QDQ) on `VitisAIExecutionProvider` (`Ryzen AI 1.9.0`, `XDNA 1`) reported fast apparent timing (`0.050–0.137 ms`) yet registered `dpu_offloaded_nodes = 0` (`14/14` CPU fallback nodes).
- **Root Cause:** The Vitis AI XIR pass (`to_xir_ops_pass.cpp`) required **4D spatial `Conv2d` `(1, 3)` tensors** and **symmetric power-of-two `XINT8` scales with zero-point-aligned bias**, while `RyzenAI 1.9.0` lacked the Phoenix (`XDNA 1`) `4x4.xclbin` binary path unless explicitly bound alongside the `1.9.0` VAIP configuration.
- **Resolution & Measured Impact:**
  - Refactored the student topology into **`Xdna1Conv2dStudent` (`var_b`: Pure-4D Pre-Sigmoid `[1, 24, 1, 30]`)** with power-of-two QDQ snapping.
  - Verified hardware execution via `EPContext` subgraph inspection: `dpu_offloaded_nodes = 1`, `silent_cpu_fallback_detected = false`, `npu_p95_ms = 0.4422 ms` (`var_b` prototype) and **`0.4372 ms`** (`sentinel_v2`, `p50 = 0.3612 ms`, `min_cosine_similarity = 0.999858`).

---

## 2. Eliminating Severe Class-Imbalance Collapse (`Macro-F1: 0.1020 -> 1.0000`)

- **Symptom Observed:** In Generation 1, real workstation telemetry windows exhibited a **`43.04:1` to `43.7:1`** normal-to-fault skew. Standard unweighted cross-entropy distillation caused the Transformer teacher and Conv2d student to over-predict the majority class (`teacher_macro_f1 = 0.1020`, `student_macro_f1 = 0.5998`).
- **Resolution & Measured Impact:**
  - Rebuilt training on `MI300X` BF16 with inverse-frequency class weights (`alpha = 0.60`, class `0` weight `0.1162` vs classes `1..8` weight `1.1105`) and chronological train/validation embargo splitting (`train = 16,332`, `val = 4,135`, `embargo_dropped = 210`).
  - Both teacher and NPU student achieved **`1.0000` Macro-F1** with **`0.0000` false-positive rate** on high-memory (`85–100%` physical RAM) healthy hard-negative traps.

---

## 3. Curing DPO Over-Optimization (`rewards/margins: 24.85 -> 3.20–5.08`)

- **Symptom Observed:** In Generation 1, running DPO for a full `82` steps pushed `eval_rewards/margins` to **`24.85`** (and `26.75` at step 40 in pre-calibration ablations). Although accuracy hit `1.0`, the over-polarized log-probability ratio caused policy collapse on rare SysOps Track A fault classes (`sysops_decision_f1` dropped from `1.0000` baseline to `0.7500`).
- **Resolution & Measured Impact:**
  - Applied **Calibrated Short-Horizon DPO** (`14` steps total, `74.1296 s` wall time on MI300X, `dpo_beta = 0.35`, `lr_dpo = 5e-6`).
  - Kept `rewards/margins` cleanly inside the stable **`3.20–5.08`** corridor (`step 2: 0.4112 -> step 10: 4.1123 -> step 12: 5.0809 -> step 14: 3.2002`) while hitting `rewards/accuracies = 1.0`.
  - Lifted `Core-24` `sysops_decision_f1` back up **`+0.1250`** (`0.7500 -> 0.8750`) and `secops_reasoning_score` to **`0.8979`** with **`0.00%`** guardrail violations. Remaining tool-domain disambiguation gaps identified in `MCP-8` (`100.0%` schema pass, `0.1250` action exact-match) were cleanly contained at runtime by the deterministic `12`-tool `MCPToolRegistry` + `McpToolExecutor`.

---

## 4. Consumer 6 GB VRAM Offload Cliff (`-ngl 16: 0.82 tok/s -> -ngl 37: 30.43 tok/s`)

- **Symptom Observed:** Running the quantized `4.68 GiB` `Q4_K_M` 8B model on an RTX 3050 (`6 GB` VRAM) with conservative layer offload (`-ngl 16` to `-ngl 32`) bottlenecked inference across PCIe memory bandwidth (`0.82–2.68 tok/s`, `TTFT p50 = 1574–5259 ms`).
- **Resolution & Measured Impact:**
  - Swept `-ngl` across `[16, 20, 24, 28, 30, 32, 37]` with quantized KV cache (`-ctk q8_0 -ctv q8_0 -fa on -c 4096`) and process thread pinning (`OMP_NUM_THREADS=2`).
  - Once all `37` layers fit inside `5,792 MiB` VRAM (`211 MiB` headroom remaining) with `-t 6` decoding threads, steady throughput jumped **`37x`** over `-ngl 16 -t 2` (**`30.43 tok/s`**, **`TTFT p50 = 323.21 ms`**, `TTFT p95 = 357.88 ms`, `prompt = 777.86 tok/s`, `100.0%` JSON schema pass).
