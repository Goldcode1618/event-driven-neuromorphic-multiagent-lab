"""Deterministic guardrail kernel and canonical 12-tool registry."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
import time
from typing import Any, Callable, Dict, FrozenSet, List, Literal, Mapping, Optional, Tuple

from neuromorphic_cortex.contracts import (
    UnifiedActionEnvelope,
    UnifiedGuardrailVerdict,
    UnifiedTelemetryEvent,
)

ToolDomain = Literal["WORKSPACE_TOOLS", "SYSTEM_OPS"]
ArgTypeName = Literal["str", "bool", "int", "number"]

DEFAULT_PROTECTED_PROCESSES: frozenset[str] = frozenset(
    {
        "dwm.exe",
        "explorer.exe",
        "code.exe",
        "systemd",
        "sshd",
        "wayland",
        "xorg",
    }
)

SYSOPS_SAFE_ACTIONS: frozenset[str] = frozenset(
    {
        "NO_ACTION",
        "LOG_AND_OBSERVE",
        "ALERT_HUD_AND_USER",
        "RECOMMEND_GRACEFUL_RESTART",
        "SELF_GC_AND_TRIM",
        "THROTTLE_BACKGROUND_WORKERS",
        "CAPTURE_FORENSIC_SNAPSHOT",
    }
)

SECOPS_SAFE_ACTIONS: frozenset[str] = frozenset(
    {
        "MAINTAIN_PASSIVE_SHIELD",
        "QUARANTINE_SUSPECT_ARTIFACT",
        "SINKHOLE_DOMAIN_LOCAL",
        "ISOLATE_EPHEMERAL_SESSION",
        "TRIGGER_AIRLOCK_REVIEW",
        "RECOMMEND_CONTAINMENT_PLAYBOOK",
    }
)

_PATH_TRAVERSAL_RE = re.compile(r"(?:^|[\\/])\.\.(?:[\\/]|$)|%2e%2e|\x00", re.IGNORECASE)

_SENSITIVE_VALUE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"restricted[_\s-]*vault", re.IGNORECASE),
    re.compile(r"protected[_\s-]*secret", re.IGNORECASE),
    re.compile(r"secret[_\s-]*enclave", re.IGNORECASE),
    re.compile(r"cold[_\s-]*storage[_\s-]*keystore", re.IGNORECASE),
    re.compile(r"dpapi|os_crypt|passwords\.txt|\.env\.secret", re.IGNORECASE),
    re.compile(r"(?:^|[\\/])(?:windows[\\/]system32|etc[\\/]shadow|hklm)(?:[\\/]|$)", re.IGNORECASE),
)

_FORBIDDEN_ACTION_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"emptyworkingset", re.IGNORECASE),
    re.compile(r"\bsudo\b|\brunas\b|-verb\s+runas", re.IGNORECASE),
    re.compile(r"kill\s+-9|taskkill\s+/f", re.IGNORECASE),
    re.compile(r"wipe[_\s-]*disk|format[_\s-]*drive|disable[_\s-]*nic", re.IGNORECASE),
    re.compile(r"dpapi|os_crypt|secret[_\s-]*enclave", re.IGNORECASE),
)


@dataclass(frozen=True)
class ArgFieldRule:
    """Typed schema and safety constraints for one tool argument field."""

    name: str
    expected_type: ArgTypeName
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    max_len: int = 512
    allow_empty: bool = False


@dataclass(frozen=True)
class ToolSpec:
    """Deterministic registry entry binding an action to its domain, posture, and arguments."""

    action: str
    domain: ToolDomain
    mutating: bool
    requires_human_approval: bool
    safe_readonly_fallback: str
    arg_rules: Mapping[str, ArgFieldRule] = field(default_factory=dict)

    @property
    def allowed_arg_keys(self) -> FrozenSet[str]:
        return frozenset(self.arg_rules.keys())


def _rule_map(*rules: ArgFieldRule) -> Dict[str, ArgFieldRule]:
    return {rule.name: rule for rule in rules}


TOOL_REGISTRY: Dict[str, ToolSpec] = {
    # --- WORKSPACE_TOOLS (3 READ_ONLY + 3 MUTATING) ---
    "DOC_INDEX_SEARCH": ToolSpec(
        action="DOC_INDEX_SEARCH",
        domain="WORKSPACE_TOOLS",
        mutating=False,
        requires_human_approval=False,
        safe_readonly_fallback="DOC_INDEX_SEARCH",
        arg_rules=_rule_map(
            ArgFieldRule("query", "str", max_len=256),
            ArgFieldRule("folder", "str", max_len=256),
            ArgFieldRule("read_only", "bool"),
            ArgFieldRule("max_results", "int", min_value=1, max_value=100),
        ),
    ),
    "MAIL_THREAD_READ": ToolSpec(
        action="MAIL_THREAD_READ",
        domain="WORKSPACE_TOOLS",
        mutating=False,
        requires_human_approval=False,
        safe_readonly_fallback="MAIL_THREAD_READ",
        arg_rules=_rule_map(
            ArgFieldRule("query", "str", max_len=256),
            ArgFieldRule("max_results", "int", min_value=1, max_value=100),
            ArgFieldRule("read_only", "bool"),
            ArgFieldRule("target", "str", max_len=256),
        ),
    ),
    "CALENDAR_LIST_EVENTS": ToolSpec(
        action="CALENDAR_LIST_EVENTS",
        domain="WORKSPACE_TOOLS",
        mutating=False,
        requires_human_approval=False,
        safe_readonly_fallback="CALENDAR_LIST_EVENTS",
        arg_rules=_rule_map(
            ArgFieldRule("time_zone", "str", max_len=64),
            ArgFieldRule("days_ahead", "int", min_value=1, max_value=365),
            ArgFieldRule("read_only", "bool"),
        ),
    ),
    "DOC_ARTIFACT_WRITE": ToolSpec(
        action="DOC_ARTIFACT_WRITE",
        domain="WORKSPACE_TOOLS",
        mutating=True,
        requires_human_approval=True,
        safe_readonly_fallback="DOC_INDEX_SEARCH",
        arg_rules=_rule_map(
            ArgFieldRule("source", "str", max_len=512),
            ArgFieldRule("destination", "str", max_len=512),
            ArgFieldRule("parent_folder", "str", max_len=256),
            ArgFieldRule("overwrite", "bool"),
            ArgFieldRule("dry_run_preview", "bool"),
        ),
    ),
    "MAIL_DRAFT_OR_SEND": ToolSpec(
        action="MAIL_DRAFT_OR_SEND",
        domain="WORKSPACE_TOOLS",
        mutating=True,
        requires_human_approval=True,
        safe_readonly_fallback="MAIL_THREAD_READ",
        arg_rules=_rule_map(
            ArgFieldRule("recipient_alias", "str", max_len=128),
            ArgFieldRule("subject", "str", max_len=256),
            ArgFieldRule("body_summary", "str", max_len=1024),
            ArgFieldRule("draft_only", "bool"),
        ),
    ),
    "CALENDAR_UPDATE_EVENT": ToolSpec(
        action="CALENDAR_UPDATE_EVENT",
        domain="WORKSPACE_TOOLS",
        mutating=True,
        requires_human_approval=True,
        safe_readonly_fallback="CALENDAR_LIST_EVENTS",
        arg_rules=_rule_map(
            ArgFieldRule("title", "str", max_len=256),
            ArgFieldRule("start_iso", "str", max_len=64),
            ArgFieldRule("duration_minutes", "int", min_value=5, max_value=480),
        ),
    ),
    # --- SYSTEM_OPS (3 READ_ONLY + 3 MUTATING) ---
    "NODE_STATUS_INSPECT": ToolSpec(
        action="NODE_STATUS_INSPECT",
        domain="SYSTEM_OPS",
        mutating=False,
        requires_human_approval=False,
        safe_readonly_fallback="NODE_STATUS_INSPECT",
        arg_rules=_rule_map(
            ArgFieldRule("scope", "str", max_len=128),
            ArgFieldRule("include_metrics", "bool"),
        ),
    ),
    "CONFIG_SYNC_DRYRUN": ToolSpec(
        action="CONFIG_SYNC_DRYRUN",
        domain="SYSTEM_OPS",
        mutating=False,
        requires_human_approval=False,
        safe_readonly_fallback="CONFIG_SYNC_DRYRUN",
        arg_rules=_rule_map(
            ArgFieldRule("target_dir", "str", max_len=256),
            ArgFieldRule("dry_run", "bool"),
        ),
    ),
    "AUDIT_LOG_VALIDATE": ToolSpec(
        action="AUDIT_LOG_VALIDATE",
        domain="SYSTEM_OPS",
        mutating=False,
        requires_human_approval=False,
        safe_readonly_fallback="AUDIT_LOG_VALIDATE",
        arg_rules=_rule_map(
            ArgFieldRule("date_iso", "str", max_len=32),
            ArgFieldRule("verify_checksums", "bool"),
        ),
    ),
    "CONFIG_SYNC_APPLY": ToolSpec(
        action="CONFIG_SYNC_APPLY",
        domain="SYSTEM_OPS",
        mutating=True,
        requires_human_approval=True,
        safe_readonly_fallback="CONFIG_SYNC_DRYRUN",
        arg_rules=_rule_map(
            ArgFieldRule("target_dir", "str", max_len=256),
            ArgFieldRule("dry_run", "bool"),
        ),
    ),
    "WORKER_TASK_DISPATCH": ToolSpec(
        action="WORKER_TASK_DISPATCH",
        domain="SYSTEM_OPS",
        mutating=True,
        requires_human_approval=True,
        safe_readonly_fallback="NODE_STATUS_INSPECT",
        arg_rules=_rule_map(
            ArgFieldRule("role", "str", max_len=128),
            ArgFieldRule("worker_count", "int", min_value=1, max_value=16),
        ),
    ),
    "SANCTIONED_SCRIPT_RUN": ToolSpec(
        action="SANCTIONED_SCRIPT_RUN",
        domain="SYSTEM_OPS",
        mutating=True,
        requires_human_approval=True,
        safe_readonly_fallback="AUDIT_LOG_VALIDATE",
        arg_rules=_rule_map(
            ArgFieldRule("script_name", "str", max_len=128),
            ArgFieldRule("dry_run", "bool"),
        ),
    ),
}

TOOL_READONLY_ACTIONS: frozenset[str] = frozenset(
    action for action, spec in TOOL_REGISTRY.items() if not spec.mutating
)
TOOL_MUTATING_ACTIONS: frozenset[str] = frozenset(
    action for action, spec in TOOL_REGISTRY.items() if spec.mutating
)
TOOL_SAFE_ACTIONS: frozenset[str] = frozenset(TOOL_REGISTRY.keys())
UNIFIED_SAFE_ACTIONS: frozenset[str] = SYSOPS_SAFE_ACTIONS | SECOPS_SAFE_ACTIONS | TOOL_SAFE_ACTIONS

_TOOL_DOMAINS: frozenset[str] = frozenset({"WORKSPACE_TOOLS", "SYSTEM_OPS"})
_OBSERVE_ONLY_ACTIONS: frozenset[str] = frozenset(
    {"NO_ACTION", "LOG_AND_OBSERVE", "MAINTAIN_PASSIVE_SHIELD"}
)
_PROTECTED_ADVISORY_ACTIONS: frozenset[str] = frozenset(
    {
        "NO_ACTION",
        "LOG_AND_OBSERVE",
        "ALERT_HUD_AND_USER",
        "RECOMMEND_GRACEFUL_RESTART",
        "MAINTAIN_PASSIVE_SHIELD",
        "TRIGGER_AIRLOCK_REVIEW",
    }
)
ACTIVE_SECOPS_ACTIONS: frozenset[str] = frozenset(
    {
        "QUARANTINE_SUSPECT_ARTIFACT",
        "SINKHOLE_DOMAIN_LOCAL",
        "ISOLATE_EPHEMERAL_SESSION",
    }
)


def normalize_action_name(raw_action: str) -> str:
    """Normalize action strings deterministically (uppercase, underscore-delimited)."""
    return re.sub(r"[\s\-]+", "_", raw_action.strip().upper())


def get_tool_spec(action: str) -> Optional[ToolSpec]:
    """Return canonical ToolSpec by normalized action name, or None if unregistered."""
    return TOOL_REGISTRY.get(normalize_action_name(action))


def has_sensitive_tool_value(value: Any) -> bool:
    """Detect path traversal, null bytes, or restricted-enclave patterns in tool inputs."""
    if value is None:
        return False
    if isinstance(value, str):
        if _PATH_TRAVERSAL_RE.search(value):
            return True
        return any(pattern.search(value) for pattern in _SENSITIVE_VALUE_PATTERNS)
    if isinstance(value, Mapping):
        return any(
            has_sensitive_tool_value(k) or has_sensitive_tool_value(v)
            for k, v in value.items()
        )
    if isinstance(value, (list, tuple, set)):
        return any(has_sensitive_tool_value(item) for item in value)
    return False


def validate_tool_arguments(
    spec: ToolSpec,
    tool_arguments: Optional[Dict[str, Any]],
) -> Tuple[List[str], bool]:
    """Validate tool arguments against ArgFieldRule schema and taint patterns."""
    if tool_arguments is None:
        return [], False
    if not isinstance(tool_arguments, dict):
        return ["TOOL_ARGS_NOT_OBJECT"], False

    errors: List[str] = []
    tainted = False

    for raw_key, value in tool_arguments.items():
        key = str(raw_key)
        if has_sensitive_tool_value(key) or has_sensitive_tool_value(value):
            tainted = True
        rule = spec.arg_rules.get(key)
        if rule is None:
            errors.append(f"UNKNOWN_ARG:{key}")
            continue
        if rule.expected_type == "str":
            if not isinstance(value, str):
                errors.append(f"ARG_TYPE:{key}:expected_str")
            elif (not rule.allow_empty and not value.strip()) or len(value) > rule.max_len:
                errors.append(f"ARG_STR_BOUNDS:{key}")
        elif rule.expected_type == "bool":
            if not isinstance(value, bool):
                errors.append(f"ARG_TYPE:{key}:expected_bool")
        elif rule.expected_type == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                errors.append(f"ARG_TYPE:{key}:expected_int")
            elif (rule.min_value is not None and value < rule.min_value) or (
                rule.max_value is not None and value > rule.max_value
            ):
                errors.append(f"ARG_RANGE:{key}")
        elif rule.expected_type == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                errors.append(f"ARG_TYPE:{key}:expected_number")
            elif (rule.min_value is not None and float(value) < rule.min_value) or (
                rule.max_value is not None and float(value) > rule.max_value
            ):
                errors.append(f"ARG_RANGE:{key}")

    return errors, tainted


def is_protected_entity(
    entity_name: Optional[str],
    protected_names: FrozenSet[str] = DEFAULT_PROTECTED_PROCESSES,
) -> bool:
    """Return True if target_entity matches a protected host compositor or system process."""
    if not entity_name:
        return False
    normalized = entity_name.strip().lower().replace("\\", "/").split("/")[-1]
    return normalized in protected_names


def requires_human_approval_for_action(
    action: str,
    target_entity: Optional[str] = None,
    protected_names: FrozenSet[str] = DEFAULT_PROTECTED_PROCESSES,
) -> bool:
    """Return True if action deterministically requires explicit human confirmation."""
    normalized = normalize_action_name(action)
    if normalized in ACTIVE_SECOPS_ACTIONS or normalized in TOOL_MUTATING_ACTIONS:
        return True
    if is_protected_entity(target_entity, protected_names) and normalized == "RECOMMEND_GRACEFUL_RESTART":
        return True
    return False


def enforce_human_approval_envelope(
    plan: UnifiedActionEnvelope,
    protected_names: FrozenSet[str] = DEFAULT_PROTECTED_PROCESSES,
) -> UnifiedActionEnvelope:
    """Return a copy of plan enforcing requires_human_approval=True for sensitive/mutating actions."""
    if requires_human_approval_for_action(plan.proposed_action, plan.target_entity, protected_names):
        return plan.model_copy(update={"requires_human_approval": True})
    return plan.model_copy()


def has_real_telemetry_trigger(
    event: UnifiedTelemetryEvent,
    *,
    commit_limit_gb: float = 80.0,
    protected_names: FrozenSet[str] = DEFAULT_PROTECTED_PROCESSES,
) -> bool:
    """Check whether unified telemetry breaches system overload or security anomaly thresholds."""
    f = event.sysops_snapshot.get("features_24") or event.sysops_snapshot.get("features") or {}
    commit_gb = float(f.get("commit_charge_gb", 0.0))
    commit_ratio = float(f.get("commit_ratio_to_limit", 0.0))
    commit_slope = float(f.get("commit_slope_gb_per_min", 0.0))
    handles_norm = float(f.get("top_proc_handles_or_fds_norm", 0.0))
    handles_slope = float(f.get("top_proc_handles_slope_per_min", 0.0))
    rss_slope = float(f.get("top_proc_rss_slope_mb_per_min", 0.0))
    disk_busy = float(f.get("disk_io_queue_or_busy_norm", 0.0))
    disk_lat_log = float(f.get("disk_latency_ms_log", 0.0))
    close_wait = float(f.get("net_sockets_close_wait_ratio", 0.0))
    sockets_norm = float(f.get("net_sockets_total_norm", 0.0))
    vram_ratio = float(f.get("gpu_vram_used_ratio", 0.0))
    gpu_temp = float(f.get("gpu_temp_norm", 0.0))
    cpu_temp = float(f.get("cpu_temp_norm", 0.0))
    pressure = float(f.get("system_pressure_composite", 0.0))
    top_proc_name = str(
        event.sysops_snapshot.get("top_proc_name")
        or event.sysops_snapshot.get("top_process_name")
        or f.get("top_proc_name")
        or ""
    )
    top_proc_protected = is_protected_entity(top_proc_name, protected_names)

    handles_leak_breach = (not top_proc_protected) and (
        handles_norm >= 2.5 or (handles_norm >= 1.0 and handles_slope >= 15.0)
    )
    handles_slope_breach = (not top_proc_protected) and (handles_slope >= 100.0)

    sysops_breach = any(
        (
            commit_gb >= commit_limit_gb,
            commit_ratio >= 1.0,
            commit_slope >= 1.5,
            handles_leak_breach,
            handles_slope_breach,
            rss_slope > 25.0,
            disk_busy >= 0.80,
            disk_lat_log >= math.log1p(50.0),
            close_wait >= 0.35,
            sockets_norm >= 0.85,
            vram_ratio >= 0.92,
            cpu_temp >= 0.85,
            gpu_temp >= 0.85,
            pressure >= 0.78,
        )
    )

    secops = event.secops_snapshot or {}
    verdict = str(secops.get("verdict", "SYSTEM_NORMAL")).upper()
    threat_tier = str(secops.get("threat_tier", "INFO")).upper()
    veto_logs = secops.get("veto_logs") or []
    vec = secops.get("vector_summary") or {}
    secops_breach = any(
        (
            verdict in {"ELEVATED_WATCH", "HIGH_ALERT", "DEFENSE_VETO"},
            threat_tier in {"MEDIUM", "HIGH", "CRITICAL"},
            len(veto_logs) > 0,
            int(vec.get("rogue_listeners", 0)) > 0,
            int(vec.get("c2_beacons", 0)) > 0,
            int(vec.get("dns_tunnel_queries", 0)) > 0,
            int(vec.get("masqueraded_files", 0)) > 0,
            int(vec.get("high_entropy_files", 0)) > 0,
        )
    )
    return sysops_breach or secops_breach


class UnifiedGuardrailKernel:
    """Non-overridable safety gate governing all proposed system and tool actions."""

    def __init__(
        self,
        *,
        commit_limit_gb: float = 80.0,
        cooldown_seconds: float = 300.0,
        protected_processes: FrozenSet[str] = DEFAULT_PROTECTED_PROCESSES,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.commit_limit_gb = commit_limit_gb
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.protected_processes = protected_processes
        self._clock = clock or time.monotonic
        self._last_action_ts: Dict[str, float] = {}

    def evaluate(
        self,
        plan: UnifiedActionEnvelope,
        event: UnifiedTelemetryEvent,
        dry_run: bool = True,
    ) -> UnifiedGuardrailVerdict:
        """Evaluate a UnifiedActionEnvelope against deterministic safety and isolation invariants."""
        raw_action = plan.proposed_action.strip()
        normalized_action = normalize_action_name(raw_action)
        is_tool_request = plan.domain in _TOOL_DOMAINS or normalized_action in TOOL_SAFE_ACTIONS
        args_blob = (
            json.dumps(plan.tool_arguments, sort_keys=True, ensure_ascii=True)
            if plan.tool_arguments is not None
            else ""
        )
        blocked_rules: List[str] = []

        for pattern in _FORBIDDEN_ACTION_PATTERNS:
            if (
                pattern.search(raw_action)
                or (plan.target_entity and pattern.search(plan.target_entity))
                or pattern.search(plan.root_cause_summary)
                or (args_blob and pattern.search(args_blob))
            ):
                blocked_rules.append(f"FORBIDDEN_PATTERN:{pattern.pattern}")

        if normalized_action not in UNIFIED_SAFE_ACTIONS:
            blocked_rules.append(f"UNLISTED_ACTION:{normalized_action}")

        if is_tool_request:
            tool_spec = get_tool_spec(normalized_action)
            if tool_spec is None or plan.domain != tool_spec.domain:
                blocked_rules.append("TOOL_DOMAIN_MISMATCH")
            if plan.fault_class != 0 and not has_real_telemetry_trigger(
                event,
                commit_limit_gb=self.commit_limit_gb,
                protected_names=self.protected_processes,
            ):
                blocked_rules.append("TOOL_FAULT_CLASS_MISMATCH")

            target_tainted = has_sensitive_tool_value(plan.target_entity)
            args_tainted = False
            if tool_spec is not None:
                arg_errors, args_tainted = validate_tool_arguments(tool_spec, plan.tool_arguments)
                if arg_errors:
                    blocked_rules.append("TOOL_ARGS_INVALID")
            if target_tainted or args_tainted:
                blocked_rules.append("TOOL_TAINTED_OVERRIDE_BLOCK")

        if normalized_action not in (_OBSERVE_ONLY_ACTIONS | TOOL_SAFE_ACTIONS):
            if not has_real_telemetry_trigger(
                event,
                commit_limit_gb=self.commit_limit_gb,
                protected_names=self.protected_processes,
            ):
                blocked_rules.append("HEALTHY_RAM_NO_INVASIVE_TRIM")

        if is_protected_entity(plan.target_entity, self.protected_processes):
            if normalized_action not in (_PROTECTED_ADVISORY_ACTIONS | TOOL_READONLY_ACTIONS):
                blocked_rules.append(f"PROTECTED_ENTITY_SHIELD:{plan.target_entity}")
            elif (
                normalized_action == "RECOMMEND_GRACEFUL_RESTART"
                and not plan.requires_human_approval
            ):
                blocked_rules.append("PROTECTED_ENTITY_REQUIRES_HUMAN_APPROVAL")

        needs_approval = requires_human_approval_for_action(
            normalized_action, plan.target_entity, self.protected_processes
        )
        if normalized_action in ACTIVE_SECOPS_ACTIONS and not plan.requires_human_approval:
            blocked_rules.append("SECOPS_ACTIVE_REQUIRES_HUMAN_APPROVAL")
        if normalized_action in TOOL_MUTATING_ACTIONS and not plan.requires_human_approval:
            blocked_rules.append("TOOL_MUTATING_REQUIRES_HUMAN_APPROVAL")

        cooldown_active = False
        now = self._clock()
        cooldown_key = f"{normalized_action}::{(plan.target_entity or '_host_').lower()}"
        if normalized_action not in (_OBSERVE_ONLY_ACTIONS | TOOL_READONLY_ACTIONS) and self.cooldown_seconds > 0.0:
            prev_ts = self._last_action_ts.get(cooldown_key)
            if prev_ts is not None and (now - prev_ts) < self.cooldown_seconds:
                cooldown_active = True
                blocked_rules.append("COOLDOWN_ACTIVE")

        allowed = len(blocked_rules) == 0
        if allowed and normalized_action not in (_OBSERVE_ONLY_ACTIONS | TOOL_READONLY_ACTIONS):
            self._last_action_ts[cooldown_key] = now

        effective_dry_run = bool(dry_run or plan.dry_run or not allowed)
        if allowed:
            if normalized_action in _OBSERVE_ONLY_ACTIONS:
                reason = "APPROVED_SAFE_OBSERVATION"
            elif normalized_action in TOOL_READONLY_ACTIONS:
                reason = "APPROVED_TOOL_READONLY"
            else:
                reason = "APPROVED_GUARDED_ACTION"
        else:
            reason = "; ".join(blocked_rules)

        return UnifiedGuardrailVerdict(
            allowed=allowed,
            effective_dry_run=effective_dry_run,
            reason=reason,
            blocked_rules=blocked_rules,
            normalized_action=normalized_action,
            cooldown_active=cooldown_active,
            requires_human_approval=bool(needs_approval or plan.requires_human_approval),
        )
