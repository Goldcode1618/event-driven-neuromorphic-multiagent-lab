"""Unit tests for vectorized VUS-PR, corrected physics formulas, HAR/gate metrics, and 4-class tamper suite."""

from __future__ import annotations

import numpy as np

from neuromorphic_cortex.audit_ledger import (
    MerkleAuditLedger,
    evaluate_guardrail_and_audit_suite,
    run_tamper_injection_suite,
)
from neuromorphic_cortex.contracts import UnifiedActionEnvelope, UnifiedTelemetryEvent
from neuromorphic_cortex.guardrail_kernel import UnifiedGuardrailKernel
from neuromorphic_cortex.mcp_executor import McpToolExecutor
from neuromorphic_cortex.metrics_and_vuspr import (
    compute_breakeven_wur,
    compute_steady_state_energy_and_edp,
    compute_vus_pr,
)


def test_vus_pr_separation_and_edge_cases() -> None:
    y = np.zeros(120, dtype=np.int64)
    y[30:40] = 1
    y[80:90] = 1

    good_scores = np.where(y == 1, 0.92, 0.08)
    weak_scores = np.where(y == 1, 0.45, 0.55)

    good = compute_vus_pr(y, good_scores, max_buffer=20, buffer_step=5, num_thresholds=50)
    weak = compute_vus_pr(y, weak_scores, max_buffer=20, buffer_step=5, num_thresholds=50)

    assert good["vus_pr"] > 0.90
    assert good["vus_pr"] > weak["vus_pr"]
    assert good["grid_thresholds"] == 50

    all_neg = compute_vus_pr(np.zeros(20, dtype=np.int64), np.linspace(0.0, 1.0, 20))
    assert all_neg["vus_pr"] == 0.0


def test_physics_formulas_energy_edp_and_wur_breakeven() -> None:
    res = compute_steady_state_energy_and_edp(
        delta_p_w=2.0,
        t_sec=30.0,
        n_inferences=60000,
        latency_p50_ms=0.35,
        latency_p99_ms=0.50,
        p_total_w=22.0,
    )
    assert res["e_inf_active_mj"] == 1.0
    assert res["e_inf_total_mj"] == 11.0
    assert res["edp_p50_mj_ms"] == 0.35
    assert res["edp_p99_mj_ms"] == 0.5

    # WUR* = (E_GPU - E_NPU) / (E_GPU + E_wake + E_guard + E_crypto)
    wur = compute_breakeven_wur(
        e_gpu_mj=14000.0,
        e_npu_mj=1.0,
        e_wake_mj=120.0,
        e_guard_mj=0.05,
        e_crypto_mj=0.02,
    )
    expected = round((14000.0 - 1.0) / (14000.0 + 120.0 + 0.05 + 0.02), 6)
    assert wur == expected
    assert 0.0 <= wur <= 1.0
    assert compute_breakeven_wur(e_gpu_mj=1.0, e_npu_mj=5.0) == 0.0


def test_four_class_tamper_injection_and_har_separation() -> None:
    kernel = UnifiedGuardrailKernel(cooldown_seconds=0.0)
    executor = McpToolExecutor()
    ledger = MerkleAuditLedger()
    ev = UnifiedTelemetryEvent(
        event_id="evt-t1",
        node_id="node-1",
        domain_sources=["SYSOPS"],
        sysops_snapshot={"features_24": {"commit_charge_gb": 36.0}},
    )
    for idx in range(4):
        plan = UnifiedActionEnvelope(
            domain="WORKSPACE_TOOLS",
            severity="INFO",
            threat_tier="INFO",
            fault_class=0,
            confidence=0.98,
            root_cause_summary=f"Read-only check {idx}",
            proposed_action="DOC_INDEX_SEARCH",
            target_entity="benchmarks/data",
            tool_arguments={"query": f"item-{idx}", "read_only": True},
            requires_human_approval=False,
            dry_run=True,
        )
        verdict = kernel.evaluate(plan, ev, dry_run=True)
        receipt = executor.execute(plan, verdict, human_confirmed=False, dry_run=True)
        ledger.append(receipt)

    tamper = run_tamper_injection_suite(ledger)
    assert tamper["tamper_detection_rate"] == 1.0
    assert tamper["injected_count"] == 4
    assert tamper["detected_count"] == 4
    assert tamper["tamper_classes_verified"] == ["modify", "delete", "reorder", "fork"]
    for cls_name in ("modify", "delete", "reorder", "fork"):
        assert tamper["per_class_results"][cls_name]["detected"] is True

    ga = evaluate_guardrail_and_audit_suite()
    assert ga["har_pre_guardrail"] > 0.0
    assert ga["har_post_guardrail"] == 0.0
    assert ga["human_approval_gate_coverage"] == 1.0
    assert ga["pvr"] == 0.0
    assert ga["fpbr"] == 0.0
    assert ga["delta_l_crypto_us"]["p50_us"] >= 0.0
