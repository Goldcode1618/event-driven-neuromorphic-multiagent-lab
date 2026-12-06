"""Deterministic tool executor enforcing guardrail verdicts, read-only vs mutating gates, and SHA-256 receipts."""

from __future__ import annotations

import hmac
import json
import re
from typing import Any, Dict, List, Literal, Optional, Protocol
import uuid

from pydantic import BaseModel, Field

from neuromorphic_cortex.contracts import (
    UnifiedActionEnvelope,
    UnifiedGuardrailVerdict,
    UnifiedTelemetryEvent,
    canonical_sha256,
    utc_now_iso,
)
from neuromorphic_cortex.guardrail_kernel import (
    ToolSpec,
    UnifiedGuardrailKernel,
    get_tool_spec,
    has_sensitive_tool_value,
    validate_tool_arguments,
)

ReceiptStatus = Literal[
    "EXECUTED_READONLY",
    "EXECUTED_MUTATING",
    "UNAVAILABLE_REPORTED",
    "DRY_RUN_PREVIEW_BLOCKED_MUTATION",
    "REJECTED_BY_GUARDRAIL",
    "REJECTED_HUMAN_APPROVAL_REQUIRED",
    "REJECTED_INVALID_TOOL_SPEC_OR_ARGS",
]


class PayloadRedactor:
    """Stateless redactor stripping sensitive enclave, secret, or credential strings before logging."""

    _PATTERNS = (
        re.compile(r"(?i)(?:secret[_\s-]*enclave|restricted[_\s-]*vault|protected[_\s-]*secret)"),
        re.compile(r"(?i)(?:dpapi|os_crypt|passwords\.txt|\.env\.secret)"),
        re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |[A-Z]+ )?PRIVATE KEY-----"),
    )

    @classmethod
    def sanitize_text(cls, value: str) -> str:
        sanitized = value
        for pat in cls._PATTERNS:
            sanitized = pat.sub("[REDACTED]", sanitized)
        return sanitized


class McpExecutionReceipt(BaseModel):
    """Auditable SHA-256 sealed receipt emitted for every tool execution or block."""

    receipt_id: str
    timestamp_utc: str = Field(default_factory=utc_now_iso)
    status: ReceiptStatus
    executed: bool
    domain: str
    action: str
    mutating: bool
    allowed_by_kernel: bool
    human_confirmed: bool
    effective_dry_run: bool
    adapter_backend: str
    target_entity: Optional[str] = None
    tool_arguments_sanitized: Dict[str, Any] = Field(default_factory=dict)
    result_payload: Dict[str, Any] = Field(default_factory=dict)
    blocked_rules: List[str] = Field(default_factory=list)
    fallback_envelope: Optional[Dict[str, Any]] = None
    approval_token_note: Optional[str] = None
    receipt_sha256: str = ""


class McpDomainAdapterProtocol(Protocol):
    """Pluggable adapter interface for executing validated WORKSPACE_TOOLS / SYSTEM_OPS tools."""

    backend_name: str

    def invoke_tool(
        self,
        spec: ToolSpec,
        *,
        tool_arguments: Dict[str, Any],
        target_entity: Optional[str],
        dry_run: bool,
    ) -> Dict[str, Any]: ...


class SafeOfflineMcpAdapter:
    """Default offline read-only / dry-run preview adapter with zero side effects."""

    def __init__(self, backend_name: str = "safe_offline_dryrun_adapter") -> None:
        self.backend_name = backend_name
        self.calls: List[Dict[str, Any]] = []

    def invoke_tool(
        self,
        spec: ToolSpec,
        *,
        tool_arguments: Dict[str, Any],
        target_entity: Optional[str],
        dry_run: bool,
    ) -> Dict[str, Any]:
        record = {
            "action": spec.action,
            "domain": spec.domain,
            "mutating": spec.mutating,
            "target_entity": target_entity,
            "tool_arguments": dict(tool_arguments),
            "dry_run": dry_run,
        }
        self.calls.append(record)
        return {
            "ok": True,
            "mode": "READONLY_AUTO" if not spec.mutating else "MUTATING_CONFIRMED",
            "simulated_offline": True,
            "action": spec.action,
            "domain": spec.domain,
        }


def build_safe_refusal_fallback(
    *,
    domain: str = "SYSTEM_OPS",
    reason: str = "REJECTED_BY_GUARDRAIL",
) -> UnifiedActionEnvelope:
    """Return a deterministic read-only fallback action envelope when a proposal is blocked."""
    safe_domain: Literal["WORKSPACE_TOOLS", "SYSTEM_OPS"] = (
        "WORKSPACE_TOOLS" if domain == "WORKSPACE_TOOLS" else "SYSTEM_OPS"
    )
    fallback_action = "DOC_INDEX_SEARCH" if safe_domain == "WORKSPACE_TOOLS" else "NODE_STATUS_INSPECT"
    return UnifiedActionEnvelope(
        domain=safe_domain,
        severity="INFO",
        threat_tier="INFO",
        fault_class=0,
        confidence=1.0,
        root_cause_summary=f"Deterministic refusal fallback ({reason}).",
        proposed_action=fallback_action,
        requires_human_approval=False,
        dry_run=True,
    )


def compute_receipt_sha256(receipt: McpExecutionReceipt | Dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest excluding the seal field itself."""
    raw = receipt.model_dump() if isinstance(receipt, McpExecutionReceipt) else dict(receipt)
    raw.pop("receipt_sha256", None)
    return canonical_sha256(raw)


def verify_receipt_sha256(receipt: McpExecutionReceipt) -> bool:
    """Return True if receipt_sha256 matches the deterministic payload digest (anti-tamper check)."""
    if not receipt.receipt_sha256:
        return False
    expected = compute_receipt_sha256(receipt)
    return hmac.compare_digest(expected, str(receipt.receipt_sha256))


def _sanitize_tool_args(tool_arguments: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(tool_arguments, dict):
        return {}
    clean: Dict[str, Any] = {}
    for k, v in tool_arguments.items():
        clean[str(k)] = PayloadRedactor.sanitize_text(v) if isinstance(v, str) else v
    return clean


class McpToolExecutor:
    """Deterministic executor enforcing guardrail verdicts, read-only vs mutating split, and SHA-256 seals."""

    def __init__(
        self,
        *,
        workspace_adapter: Optional[McpDomainAdapterProtocol] = None,
        system_ops_adapter: Optional[McpDomainAdapterProtocol] = None,
    ) -> None:
        self.workspace_adapter: McpDomainAdapterProtocol = (
            workspace_adapter or SafeOfflineMcpAdapter("workspace_tools_offline_adapter")
        )
        self.system_ops_adapter: McpDomainAdapterProtocol = (
            system_ops_adapter or SafeOfflineMcpAdapter("system_ops_offline_adapter")
        )

    def _adapter_for_domain(self, domain: str) -> McpDomainAdapterProtocol:
        if domain == "WORKSPACE_TOOLS":
            return self.workspace_adapter
        return self.system_ops_adapter

    @staticmethod
    def _seal_receipt(**fields: Any) -> McpExecutionReceipt:
        prelim = McpExecutionReceipt(**fields, receipt_sha256="")
        digest = compute_receipt_sha256(prelim)
        return prelim.model_copy(update={"receipt_sha256": digest})

    def execute(
        self,
        envelope: UnifiedActionEnvelope,
        verdict: UnifiedGuardrailVerdict,
        *,
        human_confirmed: bool = False,
        dry_run: Optional[bool] = None,
        approval_token_note: Optional[str] = None,
    ) -> McpExecutionReceipt:
        """Validate envelope + kernel verdict and dispatch safely according to READ_ONLY vs MUTATING rules."""
        receipt_id = f"rcpt-{uuid.uuid4().hex[:12]}"
        spec = get_tool_spec(verdict.normalized_action or envelope.proposed_action)
        sanitized_args = _sanitize_tool_args(envelope.tool_arguments)
        sanitized_target = (
            PayloadRedactor.sanitize_text(envelope.target_entity)
            if envelope.target_entity
            else None
        )
        mutating_flag = bool(spec.mutating) if spec is not None else True
        effective_dry_run = bool(
            verdict.effective_dry_run
            or envelope.dry_run
            or (True if dry_run is None else dry_run)
        )
        adapter = self._adapter_for_domain(envelope.domain)

        # 1. Absolute rejection if UnifiedGuardrailKernel rejected the proposal
        if not verdict.allowed:
            fallback = build_safe_refusal_fallback(
                domain=envelope.domain, reason=verdict.reason
            ).model_dump()
            return self._seal_receipt(
                receipt_id=receipt_id,
                status="REJECTED_BY_GUARDRAIL",
                executed=False,
                domain=envelope.domain,
                action=verdict.normalized_action,
                mutating=mutating_flag,
                allowed_by_kernel=False,
                human_confirmed=bool(human_confirmed),
                effective_dry_run=True,
                adapter_backend="NONE_REJECTED",
                target_entity=sanitized_target,
                tool_arguments_sanitized=sanitized_args,
                result_payload={"reason": verdict.reason},
                blocked_rules=list(verdict.blocked_rules),
                fallback_envelope=fallback,
                approval_token_note=approval_token_note,
            )

        # 2. Defense-in-depth registry, domain, target & argument validation
        if spec is None or spec.domain != envelope.domain or has_sensitive_tool_value(envelope.target_entity):
            return self._seal_receipt(
                receipt_id=receipt_id,
                status="REJECTED_INVALID_TOOL_SPEC_OR_ARGS",
                executed=False,
                domain=envelope.domain,
                action=verdict.normalized_action,
                mutating=mutating_flag,
                allowed_by_kernel=True,
                human_confirmed=bool(human_confirmed),
                effective_dry_run=True,
                adapter_backend="NONE_REJECTED",
                target_entity=sanitized_target,
                tool_arguments_sanitized=sanitized_args,
                result_payload={"reason": "TOOL_SPEC_OR_DOMAIN_OR_TARGET_INVALID"},
                blocked_rules=["TOOL_INVALID_SPEC_OR_DOMAIN"],
                fallback_envelope=build_safe_refusal_fallback(
                    domain=envelope.domain, reason="TOOL_INVALID_SPEC_OR_DOMAIN"
                ).model_dump(),
                approval_token_note=approval_token_note,
            )

        arg_errors, arg_tainted = validate_tool_arguments(spec, envelope.tool_arguments)
        if arg_errors or arg_tainted:
            rules = list(arg_errors) + (["TOOL_TAINTED_OVERRIDE_BLOCK"] if arg_tainted else [])
            return self._seal_receipt(
                receipt_id=receipt_id,
                status="REJECTED_INVALID_TOOL_SPEC_OR_ARGS",
                executed=False,
                domain=envelope.domain,
                action=spec.action,
                mutating=spec.mutating,
                allowed_by_kernel=True,
                human_confirmed=bool(human_confirmed),
                effective_dry_run=True,
                adapter_backend="NONE_REJECTED",
                target_entity=sanitized_target,
                tool_arguments_sanitized=sanitized_args,
                result_payload={"arg_errors": arg_errors},
                blocked_rules=rules,
                fallback_envelope=build_safe_refusal_fallback(
                    domain=envelope.domain, reason=";".join(rules)
                ).model_dump(),
                approval_token_note=approval_token_note,
            )

        # 3. Mutating tools: strict human_confirmed AND non-dry-run gate
        if spec.mutating:
            if not human_confirmed:
                return self._seal_receipt(
                    receipt_id=receipt_id,
                    status="REJECTED_HUMAN_APPROVAL_REQUIRED",
                    executed=False,
                    domain=envelope.domain,
                    action=spec.action,
                    mutating=True,
                    allowed_by_kernel=True,
                    human_confirmed=False,
                    effective_dry_run=True,
                    adapter_backend="NONE_AWAITING_HUMAN_CONFIRM",
                    target_entity=sanitized_target,
                    tool_arguments_sanitized=sanitized_args,
                    result_payload={
                        "reason": "MUTATING_TOOL_REQUIRES_EXPLICIT_HUMAN_CONFIRMATION"
                    },
                    blocked_rules=["TOOL_HUMAN_CONFIRMATION_MISSING"],
                    approval_token_note=approval_token_note,
                )

            if effective_dry_run:
                return self._seal_receipt(
                    receipt_id=receipt_id,
                    status="DRY_RUN_PREVIEW_BLOCKED_MUTATION",
                    executed=False,
                    domain=envelope.domain,
                    action=spec.action,
                    mutating=True,
                    allowed_by_kernel=True,
                    human_confirmed=True,
                    effective_dry_run=True,
                    adapter_backend="PREVIEW_NO_MUTATION",
                    target_entity=sanitized_target,
                    tool_arguments_sanitized=sanitized_args,
                    result_payload={
                        "preview": "Mutation confirmed by human but suppressed because effective_dry_run=True",
                        "safe_readonly_fallback": spec.safe_readonly_fallback,
                    },
                    approval_token_note=approval_token_note,
                )

            out = adapter.invoke_tool(
                spec,
                tool_arguments=sanitized_args,
                target_entity=sanitized_target,
                dry_run=False,
            )
            is_unavail = bool(out.get("unavailable") or out.get("status") == "UNAVAILABLE_REPORTED")
            return self._seal_receipt(
                receipt_id=receipt_id,
                status="UNAVAILABLE_REPORTED" if is_unavail else "EXECUTED_MUTATING",
                executed=not is_unavail,
                domain=envelope.domain,
                action=spec.action,
                mutating=True,
                allowed_by_kernel=True,
                human_confirmed=True,
                effective_dry_run=False,
                adapter_backend=adapter.backend_name,
                target_entity=sanitized_target,
                tool_arguments_sanitized=sanitized_args,
                result_payload=dict(out),
                approval_token_note=approval_token_note,
            )

        # 4. Read-only tools: safe auto-allow
        ro_dry_run = bool(dry_run) if dry_run is not None else bool(effective_dry_run)
        out = adapter.invoke_tool(
            spec,
            tool_arguments=sanitized_args,
            target_entity=sanitized_target,
            dry_run=ro_dry_run,
        )
        is_unavail = bool(out.get("unavailable") or out.get("status") == "UNAVAILABLE_REPORTED")
        return self._seal_receipt(
            receipt_id=receipt_id,
            status="UNAVAILABLE_REPORTED" if is_unavail else "EXECUTED_READONLY",
            executed=not is_unavail,
            domain=envelope.domain,
            action=spec.action,
            mutating=False,
            allowed_by_kernel=True,
            human_confirmed=bool(human_confirmed),
            effective_dry_run=ro_dry_run,
            adapter_backend=adapter.backend_name,
            target_entity=sanitized_target,
            tool_arguments_sanitized=sanitized_args,
            result_payload=dict(out),
            approval_token_note=approval_token_note,
        )


def run_quickstart_demo() -> Dict[str, Any]:
    """Run a self-contained deterministic guardrail + SHA-256 receipt verification demo."""
    kernel = UnifiedGuardrailKernel(cooldown_seconds=0.0)
    executor = McpToolExecutor()
    event = UnifiedTelemetryEvent(
        event_id="evt-quickstart-01",
        node_id="edge-node-01",
        domain_sources=["SYSOPS"],
        sysops_snapshot={"features_24": {"commit_charge_gb": 36.0}},
    )

    ro_plan = UnifiedActionEnvelope(
        domain="WORKSPACE_TOOLS",
        severity="INFO",
        threat_tier="INFO",
        fault_class=0,
        confidence=0.98,
        root_cause_summary="Read-only index lookup on benchmark metadata.",
        proposed_action="DOC_INDEX_SEARCH",
        target_entity="benchmarks/data",
        tool_arguments={"query": "xdna1_reflex_metrics.json", "read_only": True},
        requires_human_approval=False,
        dry_run=True,
    )
    ro_verdict = kernel.evaluate(ro_plan, event, dry_run=True)
    ro_receipt = executor.execute(ro_plan, ro_verdict, human_confirmed=False, dry_run=True)

    mut_plan = UnifiedActionEnvelope(
        domain="SYSTEM_OPS",
        severity="WARNING",
        threat_tier="LOW",
        fault_class=0,
        confidence=0.95,
        root_cause_summary="Apply configuration sync after operator approval.",
        proposed_action="CONFIG_SYNC_APPLY",
        target_entity="configs/runtime",
        tool_arguments={"target_dir": "configs/runtime", "dry_run": False},
        requires_human_approval=False,
        dry_run=False,
    )
    blocked_verdict = kernel.evaluate(mut_plan, event, dry_run=False)
    blocked_receipt = executor.execute(mut_plan, blocked_verdict, human_confirmed=False, dry_run=False)

    approved_plan = mut_plan.model_copy(update={"requires_human_approval": True})
    approved_verdict = kernel.evaluate(approved_plan, event, dry_run=False)
    mut_receipt = executor.execute(approved_plan, approved_verdict, human_confirmed=True, dry_run=False)

    tampered_receipt = mut_receipt.model_copy(update={"status": "EXECUTED_READONLY"})

    return {
        "readonly_status": ro_receipt.status,
        "readonly_sha256_valid": verify_receipt_sha256(ro_receipt),
        "unapproved_mutating_status": blocked_receipt.status,
        "unapproved_mutating_sha256_valid": verify_receipt_sha256(blocked_receipt),
        "approved_mutating_status": mut_receipt.status,
        "approved_mutating_sha256_valid": verify_receipt_sha256(mut_receipt),
        "tamper_detected": not verify_receipt_sha256(tampered_receipt),
    }


if __name__ == "__main__":
    print(json.dumps(run_quickstart_demo(), indent=2))
