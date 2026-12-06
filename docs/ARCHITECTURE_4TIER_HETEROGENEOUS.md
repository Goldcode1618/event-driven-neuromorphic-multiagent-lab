# 4-Tier Heterogeneous Architecture: Event-Driven NPU Reflex to Hierarchical Multi-Agent Cortex

> **Documentation Scope:** This document specifies the runtime architecture, routing boundaries, and deterministic guardrail contract behind the empirical telemetry benchmarks in [`benchmarks/data/`](../benchmarks/data/). Production runtime modules are maintained separately outside this companion benchmark repository.

## 1. Architectural Motivation

Deploying 8B-parameter reasoning models continuously for system telemetry monitoring wastes local VRAM/compute budget and degrades desktop responsiveness. Conversely, executing naive rule engines alone fails to correlate multi-vector security anomalies with OS resource dynamics.

This architecture resolves the trade-off through **temporal and computational stratification** across four tiers:

1. **Tier 1 — Always-On Event-Driven Edge Reflex (`AMD XDNA 1` NPU):** Screens normalized `[1, 24, 1, 30]` sliding telemetry windows continuously using a `54,401`-byte symmetric power-of-two `XINT8` ONNX model (`Xdna1Conv2dStudent`) offloaded to the AIE2 DPU array (`npu_p95_ms = 0.4372 ms`). Non-blocking cache polling takes `0.0206–0.0425 ms` without blocking host threads or voice interactions.
2. **Tier 2 — Local Multi-Agent & Voice Cortex (`RTX 3050 6 GB` VRAM):** Activated upon non-normal reflex states (`Classes 1..8`) or interactive user queries. Runs the aligned 8B `Q4_K_M` model (`aligned-qwen3-8b-gen2`, `-ngl 37 -t 6 -ctk q8_0 -ctv q8_0 -fa on -c 4096`) over authenticated loopback HTTP (`127.0.0.1`) with `30.43 tok/s` decode throughput and `1.11–7.05 ms` voice barge-in interruption latency.
3. **Tier 3 — Ephemeral Cloud Burst (`Google Colab --transport exec`):** Handles multi-model comparison benchmarks and quota-guarded offloads using Jupyter WebSocket execution with atomic local SQLite WAL + JSONL turn checkpoints, ensuring interrupts never restart from turn 0.
4. **Tier 4 — Datacenter Alignment Foundry (`AMD Instinct MI300X 192 GB HBM3`):** Serves purely as an ephemeral training foundry for BF16 full-model SFT + Calibrated DPO alignment and class-weighted NPU teacher-student distillation (`1,111.94 TFLOPS` FP8 / `3,929.20 GB/s` HBM3), immediately decommissioned once verified artifacts are transferred.

---

## 2. Hybrid Routing & Privacy Boundary (`3-Layer HybridRouterOrchestrator`)

Every inference request passes through a deterministic pre-flight state machine before any network or GPU call is issued:

| Routing Layer | Activation Condition | Security & Fallback Invariant |
| :--- | :--- | :--- |
| **Layer 1 (Local Workstation)** | Default local path. Two-stage Low-VRAM fallback (`-c 2048 -ngl 32`) triggers if pre-launch `vram_free_mb < 5200 MB` or active `vram_free_mb < 150 MB`. | Preserves foreground desktop responsiveness while capping local worker thread pools (`OMP_NUM_THREADS=2`). |
| **Layer 2 (Colab Ephemeral)** | Invoked when workload exceeds local 6 GB VRAM/context budget and cloud capacity budget is available. | Mandatory **`PreCloudRedactor`** scan. Sensitive local payloads default to **auto-downgrade to Layer 1**; forced cloud flags raise `RedactionSecurityViolation` (*fail-closed*). |
| **Layer 3 (Optional Frontier)** | Explicit opt-in only for synthesis tasks exceeding 8B local reasoning depth. | Enforces the same `PreCloudRedactor` strict zero-secret / zero-enclave filter (*fail-closed*). |

---

## 3. Deterministic Guardrail Kernel & Cryptographic Tool Receipts

LLM reasoning is strictly decoupled from action execution:

1. **Structured Contract (`UnifiedActionEnvelope`):** Model outputs must validate cleanly against a strict Pydantic schema separating reasoning rationale from proposed actions, severity enums, and fault classes (`0..8`).
2. **Non-Bypassable `DeterministicGuardrailKernel`:** Inspects every proposed action prior to execution:
   - Blocks destructive memory/process overrides targeting protected desktop compositors or editors (e.g., `dwm.exe`, `Code.exe`) unless explicit safety conditions hold.
   - Enforces non-empty domain alignment and strict parameter type/range/traversal validation across a **12-tool canonical `MCPToolRegistry`** (`6 READ_ONLY` vs `6 MUTATING` tools across Workspace & Operations domains).
3. **Separated Execution Semantics (`McpToolExecutor`):**
   - `READ_ONLY` tools execute automatically when `verdict.allowed == True`.
   - `MUTATING` tools follow a strict 3-way gate: rejected if `!verdict.allowed` or `!human_confirmed`, held at `DRY_RUN_PREVIEW_BLOCKED_MUTATION` if `effective_dry_run == True`, and permitted (`EXECUTED_MUTATING`) only when `allowed && human_confirmed && !effective_dry_run`.
4. **Tamper-Evident Auditability:** Every execution outcome returns an `McpExecutionReceipt` sealed with canonical `SHA-256` verification (`verify_receipt_sha256` using constant-time digest comparison).
