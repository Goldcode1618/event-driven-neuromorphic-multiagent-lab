# Reproducibility & Anonymized Hardware / Runtime Specification

All metrics reported in this repository were measured on real hardware across four compute tiers and archived in structured form under [`benchmarks/data/`](../benchmarks/data/). No live cloud credentials, personal paths, or proprietary weights are included in this repository.

---

## 1. Hardware & Software Testbed Matrix (Anonymized)

| Tier | Platform Role | CPU / GPU / NPU Hardware | Memory / VRAM | Software & Execution Stack |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1 (NPU)** | Always-On Edge Telemetry Reflex | AMD Ryzen 5 8600G NPU (`XDNA 1` Phoenix, `[AMD_AIE2_4x4_Overlay]`) | Shared DDR5 | Windows 11 Pro (`x86_64`), Ryzen AI `1.9.0`, ONNX Runtime `1.30.0` (`VitisAIExecutionProvider`), XRT `2.21.0`, Phoenix `4x4.xclbin` |
| **Tier 1 (iGPU/CPU)** | Baseline Comparison Backends | AMD Radeon 760M (`RDNA 3`) & Ryzen 5 8600G (`Zen 4` 6C/12T AVX-512) | 32 GB DDR5 (approx. 27.38 GB usable with UMA) | `DmlExecutionProvider` (`DirectML`), `CPUExecutionProvider` |
| **Tier 2 (Local GPU)** | Interactive Multi-Agent & Voice Cortex | NVIDIA GeForce RTX 3050 (`6 GB` VRAM) + Local Audio/VAD | 6,144 MiB VRAM | `llama.cpp` (`llama-server`, CUDA), `-ngl 37 -t 6 -c 4096 -ctk q8_0 -ctv q8_0 -fa on`, `faster-whisper` (`small`), `silero-vad` ONNX CPU, `PyAV` in-memory resampling |
| **Tier 3 (Ephemeral Cloud)** | Multi-Model Bake-Off & Weight Merge | Google Colab `NVIDIA T4` (`15–16 GB` VRAM) & `CPU High-RAM` (`~51 GB` RAM) | 15–16 GB / 51 GB | Jupyter Kernel WebSocket `--transport exec`, `llama-cpp-python 0.3.25` (CUDA 12.5), atomic local SQLite WAL checkpointing |
| **Tier 4 (Foundry)** | Full-Scale Alignment & Distillation | AMD Instinct `MI300X` (`gfx942`, CDNA 3) | 192 GB HBM3 | ROCm / HIP `7.x`, `torch+rocm`, `transformers`, `peft`, `trl` (`SFTTrainer` BF16 + `DPOTrainer`), `rocprofv3` |

---

## 2. Evaluation Suites & Verification Gates

1. **Cross-Backend Micro-Workload (`test_model.onnx`, `Batch=1`):** Isolates backend dispatch overhead between `VitisAIExecutionProvider` (`XDNA 1 INT8`), `DmlExecutionProvider` (`RDNA 3 FP32`), and `CPUExecutionProvider` (`Zen 4 AVX-512 FP32`).
2. **Temporal Reflex (`[1, 24, 1, 30]` Sliding Window):** Tests `24` normalized OS telemetry features over `30` timesteps across `9` fault classes (`0..8`), audited against a chronological `>= 30`-frame embargo split and `85–100%` high-physical-RAM healthy hard negatives.
3. **Multi-Turn Agentic Benchmarks (`Core-24` & `MCP-8`):**
   - `Core-24` (`12` scenarios / `24` turns): Covers SysOps Track A fault triage, SecOps Track B multi-vector defensive reasoning, cross-domain correlation, and adversarial guardrail traps.
   - `MCP-8` (`4` scenarios / `8` turns): Evaluates canonical tool disambiguation and deterministic parameter enforcement across a 12-tool registry.

---

## 3. Reproducing Verification & Figures Offline

```bash
# Install lightweight visualization & test dependencies in an isolated environment
pip install -e ".[dev]"

# Verify repository hygiene, anonymization/secret compliance, and 10 MB binary limit
python scripts/audit_public_sanitization.py

# Regenerate all 300-DPI figures from benchmarks/data/
python scripts/generate_benchmark_charts.py --output-dir figures

# Execute full integrity, schema parity, and figure smoke tests
pytest -v tests/test_repo_integrity_and_sanitization.py
```
