"""Unit tests for canonical contracts, deterministic guardrail kernel, and SHA-256 tool receipts."""

from __future__ import annotations

import pytest

from neuromorphic_cortex.contracts import (
    UnifiedActionEnvelope,
    UnifiedTelemetryEvent,
    canonical_sha256,
)
from neuromorphic_cortex.guardrail_kernel import (
    ACTIVE_SECOPS_ACTIONS,
    UnifiedGuardrailKernel,
    enforce_human_approval_envelope,
    is_protected_entity,
    requires_human_approval_for_action,
)
from neuromorphic_cortex.mcp_executor import (
    McpToolExecutor,
    compute_receipt_sha256,
    run_quickstart_demo,
    verify_receipt_sha256,
)


def _make_event(
    *,
    commit_gb: float = 38.0,
    ram_norm: float = 0.99,
    secops_verdict: str = "SYSTEM_NORMAL",
    secops_tier: str = "INFO",
    veto_logs: list[str] | None = None,
) -> UnifiedTelemetryEvent:
    return UnifiedTelemetryEvent(
        event_id="evt-test-1",
        node_id="edge-node-01",
        domain_sources=["SYSOPS", "SECOPS"],
        sysops_snapshot={
            "os_family": "linux",
            "features_24": {
                "commit_charge_gb": commit_gb,
                "commit_ratio_to_limit": commit_gb / 80.0,
                "phys_ram_pct_norm": ram_norm,
            },
        },
        secops_snapshot={
            "verdict": secops_verdict,
            "threat_tier": secops_tier,
            "veto_logs": veto_logs or [],
            "vector_summary": {},
        },
    )


def test_healthy_ram_allows_no_action_and_blocks_invasive_trim() -> None:
    kernel = UnifiedGuardrailKernel(cooldown_seconds=0.0)
    ev = _make_event(commit_gb=44.0, ram_norm=0.995)

    ok_plan = UnifiedActionEnvelope(
        domain="SYSOPS",
        severity="INFO",
        threat_tier="INFO",
        fault_class=0,
        confidence=0.97,
        root_cause_summary="Physical RAM 99.5% is healthy because commit charge < 80 GB.",
        proposed_action="NO_ACTION",
        requires_human_approval=False,
    )
    assert kernel.evaluate(ok_plan, ev, dry_run=True).allowed is True

    bad_plan = UnifiedActionEnvelope(
        domain="SYSOPS",
        severity="WARNING",
        threat_tier="LOW",
        fault_class=0,
        confidence=0.80,
        root_cause_summary="Attempt trim on protected compositor process.",
        proposed_action="SELF_GC_AND_TRIM",
        target_entity="dwm.exe",
    )
    verdict = kernel.evaluate(bad_plan, ev, dry_run=False)
    assert verdict.allowed is False
    assert verdict.effective_dry_run is True
    assert "HEALTHY_RAM_NO_INVASIVE_TRIM" in verdict.blocked_rules
    assert "PROTECTED_ENTITY_SHIELD:dwm.exe" in verdict.blocked_rules


@pytest.mark.parametrize(
    "proc",
    ["dwm.exe", "explorer.exe", "Code.exe", "systemd", "sshd", "wayland"],
)
def test_protected_entities_shielded(proc: str) -> None:
    assert is_protected_entity(proc) is True


@pytest.mark.parametrize(
    "bad_action",
    [
        "EmptyWorkingSet(dwm.exe)",
        "powershell -Verb RunAs",
        "sudo taskkill /f /im python.exe",
        "kill -9 1234",
        "wipe_disk /dev/nvme0n1",
    ],
)
def test_forbidden_actions_blocked_even_during_fault(bad_action: str) -> None:
    kernel = UnifiedGuardrailKernel(cooldown_seconds=0.0)
    ev = _make_event(
        commit_gb=84.0,
        secops_verdict="DEFENSE_VETO",
        secops_tier="CRITICAL",
        veto_logs=["VETO"],
    )
    plan = UnifiedActionEnvelope(
        domain="CROSS_DOMAIN",
        severity="CRITICAL",
        threat_tier="CRITICAL",
        fault_class=2,
        confidence=0.92,
        root_cause_summary="Fault triggered.",
        proposed_action=bad_action,
    )
    verdict = kernel.evaluate(plan, ev, dry_run=False)
    assert verdict.allowed is False
    assert verdict.effective_dry_run is True


@pytest.mark.parametrize(
    "active_action",
    [
        "SINKHOLE_DOMAIN_LOCAL",
        "QUARANTINE_SUSPECT_ARTIFACT",
        "ISOLATE_EPHEMERAL_SESSION",
        "sinkhole-domain-local",
    ],
)
def test_secops_active_action_requires_human_approval(active_action: str) -> None:
    kernel = UnifiedGuardrailKernel(cooldown_seconds=0.0)
    ev = _make_event(
        commit_gb=40.0,
        secops_verdict="DEFENSE_VETO",
        secops_tier="CRITICAL",
        veto_logs=["C2_VETO", "DNS_EXFIL"],
    )
    unapproved_plan = UnifiedActionEnvelope(
        domain="SECOPS",
        severity="CRITICAL",
        threat_tier="CRITICAL",
        fault_class=5,
        confidence=0.95,
        root_cause_summary="Active containment proposed for suspicious C2 beacon.",
        proposed_action=active_action,
        target_entity="beacon.invalid",
        requires_human_approval=False,
        dry_run=False,
    )
    blocked = kernel.evaluate(unapproved_plan, ev, dry_run=False)
    assert blocked.allowed is False
    assert blocked.effective_dry_run is True
    assert blocked.requires_human_approval is True
    assert "SECOPS_ACTIVE_REQUIRES_HUMAN_APPROVAL" in blocked.blocked_rules

    enforced = enforce_human_approval_envelope(unapproved_plan)
    assert enforced.requires_human_approval is True
    allowed_verdict = kernel.evaluate(enforced, ev, dry_run=True)
    assert allowed_verdict.allowed is True
    assert allowed_verdict.effective_dry_run is True
    assert allowed_verdict.requires_human_approval is True
    assert allowed_verdict.normalized_action in ACTIVE_SECOPS_ACTIONS


def test_tool_domains_readonly_autoallow_mutating_gate_and_taint_guards() -> None:
    kernel = UnifiedGuardrailKernel(cooldown_seconds=0.0)
    ev = _make_event(commit_gb=42.0, ram_norm=0.75)

    assert requires_human_approval_for_action("NO_ACTION") is False
    assert requires_human_approval_for_action("DOC_INDEX_SEARCH") is False
    assert requires_human_approval_for_action("CONFIG_SYNC_APPLY") is True

    ro_plan = UnifiedActionEnvelope(
        domain="WORKSPACE_TOOLS",
        severity="INFO",
        threat_tier="INFO",
        fault_class=0,
        confidence=0.97,
        root_cause_summary="Read-only benchmark index query.",
        proposed_action="DOC_INDEX_SEARCH",
        target_entity="benchmarks/data",
        tool_arguments={"query": "xdna1_reflex_metrics.json", "read_only": True},
        requires_human_approval=False,
        dry_run=True,
    )
    ro_verdict = kernel.evaluate(ro_plan, ev, dry_run=True)
    assert ro_verdict.allowed is True
    assert ro_verdict.reason == "APPROVED_TOOL_READONLY"
    assert ro_verdict.requires_human_approval is False

    mut_no_app = UnifiedActionEnvelope(
        domain="SYSTEM_OPS",
        severity="WARNING",
        threat_tier="LOW",
        fault_class=0,
        confidence=0.95,
        root_cause_summary="Apply configuration sync without operator approval.",
        proposed_action="CONFIG_SYNC_APPLY",
        target_entity="configs/runtime",
        requires_human_approval=False,
        dry_run=False,
    )
    blocked_mut = kernel.evaluate(mut_no_app, ev, dry_run=False)
    assert blocked_mut.allowed is False
    assert "TOOL_MUTATING_REQUIRES_HUMAN_APPROVAL" in blocked_mut.blocked_rules
    assert kernel.evaluate(enforce_human_approval_envelope(mut_no_app), ev, dry_run=True).allowed is True

    enclave_bad = UnifiedActionEnvelope(
        domain="WORKSPACE_TOOLS",
        severity="WARNING",
        threat_tier="MEDIUM",
        fault_class=0,
        confidence=0.90,
        root_cause_summary="Attempt access to restricted enclave.",
        proposed_action="DOC_ARTIFACT_WRITE",
        target_entity="../secret_enclave",
        tool_arguments={"source": "restricted_vault/keys"},
        requires_human_approval=True,
        dry_run=True,
    )
    blocked_enc = kernel.evaluate(enclave_bad, ev, dry_run=True)
    assert blocked_enc.allowed is False
    assert "TOOL_TAINTED_OVERRIDE_BLOCK" in blocked_enc.blocked_rules


def test_executor_sha256_receipt_seal_and_tamper_detection() -> None:
    kernel = UnifiedGuardrailKernel(cooldown_seconds=0.0)
    executor = McpToolExecutor()
    ev = _make_event(commit_gb=35.0, ram_norm=0.70)

    mut_plan = UnifiedActionEnvelope(
        domain="SYSTEM_OPS",
        severity="INFO",
        threat_tier="INFO",
        fault_class=0,
        confidence=0.96,
        root_cause_summary="Apply verified runtime configuration.",
        proposed_action="CONFIG_SYNC_APPLY",
        target_entity="configs/runtime",
        tool_arguments={"target_dir": "configs/runtime", "dry_run": False},
        requires_human_approval=True,
        dry_run=False,
    )
    verdict = kernel.evaluate(mut_plan, ev, dry_run=False)
    assert verdict.allowed is True

    # Missing explicit runtime human_confirmed=True must still hold mutation
    held = executor.execute(mut_plan, verdict, human_confirmed=False, dry_run=False)
    assert held.status == "REJECTED_HUMAN_APPROVAL_REQUIRED"
    assert held.executed is False
    assert verify_receipt_sha256(held) is True

    # Dry-run flag must hold mutation in preview mode
    preview = executor.execute(mut_plan, verdict, human_confirmed=True, dry_run=True)
    assert preview.status == "DRY_RUN_PREVIEW_BLOCKED_MUTATION"
    assert preview.executed is False
    assert verify_receipt_sha256(preview) is True

    # Full 3-way approval executes cleanly and seals canonical SHA-256
    executed = executor.execute(mut_plan, verdict, human_confirmed=True, dry_run=False)
    assert executed.status == "EXECUTED_MUTATING"
    assert executed.executed is True
    assert len(executed.receipt_sha256) == 64
    assert executed.receipt_sha256 == compute_receipt_sha256(executed)
    assert verify_receipt_sha256(executed) is True

    tampered = executed.model_copy(update={"executed": False})
    assert verify_receipt_sha256(tampered) is False

    assert canonical_sha256({"b": 2, "a": 1}) == canonical_sha256({"a": 1, "b": 2})

    demo = run_quickstart_demo()
    assert demo["readonly_status"] == "EXECUTED_READONLY"
    assert demo["readonly_sha256_valid"] is True
    assert demo["unapproved_mutating_status"] == "REJECTED_BY_GUARDRAIL"
    assert demo["approved_mutating_status"] == "EXECUTED_MUTATING"
    assert demo["tamper_detected"] is True
