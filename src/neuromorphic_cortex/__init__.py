"""Standalone deterministic contracts, guardrail kernel, SHA-256 receipts, metrology, and benchmarks."""

from __future__ import annotations

from importlib import import_module
from typing import Any, Dict, Tuple

_EXPORTS: Dict[str, Tuple[str, str]] = {
    "CheckpointRecord": ("neuromorphic_cortex.contracts", "CheckpointRecord"),
    "ComputeDecision": ("neuromorphic_cortex.contracts", "ComputeDecision"),
    "ComputeTierId": ("neuromorphic_cortex.contracts", "ComputeTierId"),
    "OrchestratorState": ("neuromorphic_cortex.contracts", "OrchestratorState"),
    "UnifiedActionEnvelope": ("neuromorphic_cortex.contracts", "UnifiedActionEnvelope"),
    "UnifiedGuardrailVerdict": ("neuromorphic_cortex.contracts", "UnifiedGuardrailVerdict"),
    "UnifiedTelemetryEvent": ("neuromorphic_cortex.contracts", "UnifiedTelemetryEvent"),
    "WorkloadSpec": ("neuromorphic_cortex.contracts", "WorkloadSpec"),
    "canonical_sha256": ("neuromorphic_cortex.contracts", "canonical_sha256"),
    "utc_now_iso": ("neuromorphic_cortex.contracts", "utc_now_iso"),
    "ArgFieldRule": ("neuromorphic_cortex.guardrail_kernel", "ArgFieldRule"),
    "DEFAULT_PROTECTED_PROCESSES": ("neuromorphic_cortex.guardrail_kernel", "DEFAULT_PROTECTED_PROCESSES"),
    "TOOL_REGISTRY": ("neuromorphic_cortex.guardrail_kernel", "TOOL_REGISTRY"),
    "ToolSpec": ("neuromorphic_cortex.guardrail_kernel", "ToolSpec"),
    "UnifiedGuardrailKernel": ("neuromorphic_cortex.guardrail_kernel", "UnifiedGuardrailKernel"),
    "enforce_human_approval_envelope": (
        "neuromorphic_cortex.guardrail_kernel",
        "enforce_human_approval_envelope",
    ),
    "get_tool_spec": ("neuromorphic_cortex.guardrail_kernel", "get_tool_spec"),
    "has_real_telemetry_trigger": ("neuromorphic_cortex.guardrail_kernel", "has_real_telemetry_trigger"),
    "has_sensitive_tool_value": ("neuromorphic_cortex.guardrail_kernel", "has_sensitive_tool_value"),
    "is_protected_entity": ("neuromorphic_cortex.guardrail_kernel", "is_protected_entity"),
    "normalize_action_name": ("neuromorphic_cortex.guardrail_kernel", "normalize_action_name"),
    "requires_human_approval_for_action": (
        "neuromorphic_cortex.guardrail_kernel",
        "requires_human_approval_for_action",
    ),
    "validate_tool_arguments": ("neuromorphic_cortex.guardrail_kernel", "validate_tool_arguments"),
    "McpDomainAdapterProtocol": ("neuromorphic_cortex.mcp_executor", "McpDomainAdapterProtocol"),
    "McpExecutionReceipt": ("neuromorphic_cortex.mcp_executor", "McpExecutionReceipt"),
    "McpToolExecutor": ("neuromorphic_cortex.mcp_executor", "McpToolExecutor"),
    "PayloadRedactor": ("neuromorphic_cortex.mcp_executor", "PayloadRedactor"),
    "SafeOfflineMcpAdapter": ("neuromorphic_cortex.mcp_executor", "SafeOfflineMcpAdapter"),
    "compute_receipt_sha256": ("neuromorphic_cortex.mcp_executor", "compute_receipt_sha256"),
    "verify_receipt_sha256": ("neuromorphic_cortex.mcp_executor", "verify_receipt_sha256"),
    "evaluate_xdna1_strict_gates": ("neuromorphic_cortex.xdna1_validator", "evaluate_xdna1_strict_gates"),
    "find_ryzen_ai_xclbin": ("neuromorphic_cortex.xdna1_validator", "find_ryzen_ai_xclbin"),
    "find_vaip_config": ("neuromorphic_cortex.xdna1_validator", "find_vaip_config"),
    "inspect_optimized_onnx_nodes": (
        "neuromorphic_cortex.xdna1_validator",
        "inspect_optimized_onnx_nodes",
    ),
    "run_xdna1_validation_subprocess": (
        "neuromorphic_cortex.xdna1_validator",
        "run_xdna1_validation_subprocess",
    ),
    "validate_onnx_in_current_process": (
        "neuromorphic_cortex.xdna1_validator",
        "validate_onnx_in_current_process",
    ),
    "compute_breakeven_wur": ("neuromorphic_cortex.metrics_and_vuspr", "compute_breakeven_wur"),
    "compute_latency_stats_ms": ("neuromorphic_cortex.metrics_and_vuspr", "compute_latency_stats_ms"),
    "compute_steady_state_energy_and_edp": (
        "neuromorphic_cortex.metrics_and_vuspr",
        "compute_steady_state_energy_and_edp",
    ),
    "compute_vus_pr": ("neuromorphic_cortex.metrics_and_vuspr", "compute_vus_pr"),
    "compute_wakeup_and_detection_rates": (
        "neuromorphic_cortex.metrics_and_vuspr",
        "compute_wakeup_and_detection_rates",
    ),
    "AMDuProfPowerCollector": ("neuromorphic_cortex.power_metrology", "AMDuProfPowerCollector"),
    "MetrologyToolUnavailableError": (
        "neuromorphic_cortex.power_metrology",
        "MetrologyToolUnavailableError",
    ),
    "MockPowerCollector": ("neuromorphic_cortex.power_metrology", "MockPowerCollector"),
    "SteadyStatePowerSummary": ("neuromorphic_cortex.power_metrology", "SteadyStatePowerSummary"),
    "read_nvml_power_samples": ("neuromorphic_cortex.power_metrology", "read_nvml_power_samples"),
    "summarize_differential_power": (
        "neuromorphic_cortex.power_metrology",
        "summarize_differential_power",
    ),
    "ChainedAuditEntry": ("neuromorphic_cortex.audit_ledger", "ChainedAuditEntry"),
    "MerkleAuditLedger": ("neuromorphic_cortex.audit_ledger", "MerkleAuditLedger"),
    "compute_merkle_root": ("neuromorphic_cortex.audit_ledger", "compute_merkle_root"),
    "evaluate_guardrail_and_audit_suite": (
        "neuromorphic_cortex.audit_ledger",
        "evaluate_guardrail_and_audit_suite",
    ),
    "run_tamper_injection_suite": ("neuromorphic_cortex.audit_ledger", "run_tamper_injection_suite"),
    "TraceDataset": ("neuromorphic_cortex.benchmark_harness", "TraceDataset"),
    "generate_canonical_synthetic_trace": (
        "neuromorphic_cortex.benchmark_harness",
        "generate_canonical_synthetic_trace",
    ),
    "load_public_anomaly_trace": ("neuromorphic_cortex.benchmark_harness", "load_public_anomaly_trace"),
    "run_b1_b4_benchmark": ("neuromorphic_cortex.benchmark_harness", "run_b1_b4_benchmark"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    return getattr(import_module(mod_name), attr_name)
