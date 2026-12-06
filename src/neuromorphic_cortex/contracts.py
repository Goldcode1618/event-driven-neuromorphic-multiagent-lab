"""Canonical contracts for unified telemetry, action envelopes, checkpoints, and compute FSM."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def canonical_sha256(obj: Any) -> str:
    """Compute deterministic SHA-256 hex digest of a JSON-serializable object."""
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class UnifiedTelemetryEvent(BaseModel):
    """Unified telemetry envelope combining host system and security signals."""

    schema_version: str = "neuromorphic_cortex.telemetry.v1"
    event_id: str = Field(min_length=1, max_length=128)
    timestamp_utc: str = Field(default_factory=utc_now_iso)
    node_id: str = Field(min_length=1, max_length=64)
    domain_sources: List[Literal["SYSOPS", "SECOPS"]] = Field(min_length=1)
    redaction_applied: bool = True
    sysops_snapshot: Dict[str, Any] = Field(default_factory=dict)
    secops_snapshot: Dict[str, Any] = Field(default_factory=dict)


class UnifiedActionEnvelope(BaseModel):
    """Strict structured output contract expected from evaluated reasoning models."""

    domain: Literal[
        "SYSOPS",
        "SECOPS",
        "CROSS_DOMAIN",
        "WORKSPACE_TOOLS",
        "SYSTEM_OPS",
    ]
    severity: Literal["INFO", "WARNING", "CRITICAL"]
    threat_tier: Literal["INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
    fault_class: int = Field(ge=0, le=8)
    confidence: float = Field(ge=0.0, le=1.0)
    root_cause_summary: str = Field(min_length=4, max_length=1200)
    proposed_action: str = Field(min_length=2, max_length=128)
    target_entity: Optional[str] = Field(default=None, max_length=256)
    tool_arguments: Optional[Dict[str, Any]] = Field(default=None)
    requires_human_approval: bool = True
    dry_run: bool = True

    @field_validator("proposed_action")
    @classmethod
    def normalize_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("proposed_action cannot be empty")
        return cleaned


class UnifiedGuardrailVerdict(BaseModel):
    """Deterministic safety verdict emitted by UnifiedGuardrailKernel."""

    allowed: bool
    effective_dry_run: bool
    reason: str
    blocked_rules: List[str] = Field(default_factory=list)
    normalized_action: str
    cooldown_active: bool = False
    requires_human_approval: bool = False


class ComputeTierId(str, Enum):
    """Supported compute tiers in the heterogeneous edge-to-cloud hierarchy."""

    LOCAL_NPU_XDNA1 = "LOCAL_NPU_XDNA1"
    LOCAL_GPU_EDGE = "LOCAL_GPU_EDGE"
    LOCAL_CPU_FALLBACK = "LOCAL_CPU_FALLBACK"
    EPHEMERAL_CPU_HIGHRAM = "EPHEMERAL_CPU_HIGHRAM"
    EPHEMERAL_GPU_T4 = "EPHEMERAL_GPU_T4"
    EPHEMERAL_GPU_L4 = "EPHEMERAL_GPU_L4"
    EPHEMERAL_GPU_A100 = "EPHEMERAL_GPU_A100"
    FOUNDRY_GPU_MI300X = "FOUNDRY_GPU_MI300X"


class OrchestratorState(str, Enum):
    """Finite state machine states for adaptive compute placement."""

    IDLE = "IDLE"
    DRY_RUN_SIM = "DRY_RUN_SIM"
    PRE_FLIGHT_ADMISSION = "PRE_FLIGHT_ADMISSION"
    AWAITING_USER_APPROVAL = "AWAITING_USER_APPROVAL"
    PROVISIONING_EPHEMERAL = "PROVISIONING_EPHEMERAL"
    ACTIVE_INFERENCE = "ACTIVE_INFERENCE"
    EPHEMERAL_TEARDOWN = "EPHEMERAL_TEARDOWN"
    FALLBACK_LOCAL = "FALLBACK_LOCAL"


class WorkloadSpec(BaseModel):
    """Immutable compute request specification evaluated by the orchestrator."""

    job_id: str = Field(min_length=1, max_length=64)
    model_id: str = Field(min_length=1, max_length=128)
    quantization: str = Field(default="Q4_K_M", max_length=32)
    estimated_vram_gb: float = Field(ge=0.0)
    context_tokens: int = Field(default=4096, ge=512, le=131072)
    max_wall_clock_sec: int = Field(default=1800, ge=60, le=5400)
    idle_timeout_sec: int = Field(default=300, ge=30, le=1800)
    requires_gpu: bool = True
    prefer_local_gpu_baseline: bool = True
    user_approved_escalation: bool = False
    dry_run: bool = True


class ComputeDecision(BaseModel):
    """Deterministic admission and tier placement result."""

    state: OrchestratorState
    selected_tier: ComputeTierId
    execution_plane: Literal["HOST_LOCAL", "EPHEMERAL_CLOUD"]
    requires_user_approval: bool = False
    dry_run: bool = True
    reason: str
    fallback_triggered: bool = False


class CheckpointRecord(BaseModel):
    """Atomic per-turn stateless checkpoint record with SHA-256 integrity hash."""

    run_id: str = Field(min_length=1, max_length=64)
    scenario_id: str = Field(min_length=1, max_length=64)
    turn_index: int = Field(ge=0)
    model_id: str = Field(min_length=1, max_length=128)
    quantization: str = Field(min_length=1, max_length=32)
    tier_used: str = Field(min_length=1, max_length=32)
    messages: List[Dict[str, str]]
    response_payload: Dict[str, Any] = Field(default_factory=dict)
    metrics: Dict[str, Any] = Field(default_factory=dict)
    state_sha256: str = ""
    created_utc: str = Field(default_factory=utc_now_iso)
