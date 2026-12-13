"""Shared blackboard ProjectState with Git-bound transactional checkpoints."""

from __future__ import annotations

import os
import tempfile
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

_STATE_IO_LOCK = threading.RLock()
_REPLACE_RETRY_DELAYS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.5, 0.5)


def _replace_state_atomically(source: str, target: Path) -> None:
    """Retry brief Windows sharing/access conflicts without weakening atomic writes."""
    for attempt in range(len(_REPLACE_RETRY_DELAYS) + 1):
        try:
            os.replace(source, target)
            return
        except OSError as exc:
            if getattr(exc, "winerror", None) not in {5, 32, 33} or attempt == len(
                _REPLACE_RETRY_DELAYS
            ):
                raise
            time.sleep(_REPLACE_RETRY_DELAYS[attempt])


NodeStatus = Literal["pending", "in_progress", "completed", "failed", "blocked", "skipped"]

TopologyTier = Literal["L0", "L1", "L2", "L3"]
TopologyMode = Literal["off", "auto", "L0", "L1", "L2", "L3"]
DispositionAction = Literal["accept_patch", "accept_note", "rebut"]
RebuttalReason = Literal[
    "scope_creep", "false_positive", "gate_covered", "implementation_detail", "none"
]

PipelineStatus = Literal[
    "initialized",
    "planning",
    "waiting_for_approval",
    "running",
    "paused",
    "replanning",
    "completed",
    "escalated",
    "failed",
    "aborted",
]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


class FileSliceRef(BaseModel):
    """Explicit verbatim line-range reference into a workspace file."""

    path: str
    start_line: int = Field(default=1, ge=1)
    end_line: int = Field(default=120, ge=1)
    reason: str = ""


class ContextRefs(BaseModel):
    """Reference IDs emitted by Architect; unpacked verbatim by ContextPacker."""

    wiki_sections: list[str] = Field(default_factory=list)
    rag_ids: list[str] = Field(default_factory=list)
    reuse_symbols: list[str] = Field(default_factory=list)
    file_slices: list[FileSliceRef] = Field(default_factory=list)
    mcp_resources: list[str] = Field(default_factory=list)


class InterfaceContract(BaseModel):
    """Runnable/verifiable interface specification for a task node."""

    name: str
    file_path: str
    signature: str
    description: str = ""
    invariants: list[str] = Field(default_factory=list)


class ContractAmendmentRequest(BaseModel):
    """Formal appeal submitted by a worker when a contract test or spec has a defect."""

    request_id: str = Field(default_factory=lambda: f"amend_{uuid.uuid4().hex[:10]}")
    node_id: str
    requested_by: str = "coder"
    target_test_files: list[str] = Field(default_factory=list)
    reason: str
    proposed_change: str
    status: Literal["pending", "approved", "rejected"] = "pending"
    decision_note: str = ""
    decided_by: str | None = None
    applied: bool = False
    approved_initial_digests: dict[str, str] = Field(default_factory=dict)
    applied_file_digests: dict[str, str] = Field(default_factory=dict)
    restored_from_empty_turn: bool = False
    created_at: str = Field(default_factory=_utc_now)


class DependencyDraft(BaseModel):
    """A worker's request to use a package the project does not declare yet."""

    package: str = Field(..., min_length=1, max_length=100)
    reason: str = Field(..., min_length=1)
    purpose: Literal["tool", "runtime"] = "runtime"


class DependencyRequest(BaseModel):
    """An install that needs the user's approval because the project does not declare it.

    Mirrors a permission prompt: the worker proposes, the user decides. ``runtime`` packages
    are also added to ``[project].dependencies`` once approved; ``tool`` packages are only
    installed into the target environment.
    """

    request_id: str = Field(default_factory=lambda: f"dep_{uuid.uuid4().hex[:10]}")
    node_id: str
    requested_by: Literal["coder", "tester"] = "tester"
    package: str
    reason: str = ""
    purpose: Literal["tool", "runtime"] = "tool"
    status: Literal["pending", "approved", "rejected", "installed", "failed"] = "pending"
    decision_note: str = ""
    decided_by: str | None = None
    install_log: str = ""
    declared_in_project: bool = False
    created_at: str = Field(default_factory=_utc_now)


class NodeFailureRecord(BaseModel):
    """Structured diagnostic captured from a failed Coder/Tester/Gate turn."""

    round_num: int = Field(ge=1)
    source: Literal[
        "coder",
        "tester",
        "integration_gate",
        "security_audit",
        "circuit_breaker",
        "environment",
        "test_authoring",
    ]
    fingerprint_id: str | None = None
    category: str = "unknown"
    summary: str
    raw_excerpt: str = ""
    log_path: str | None = None
    timestamp: str = Field(default_factory=_utc_now)


class TaskNode(BaseModel):
    """Single unit of work in the Architect task DAG."""

    id: str
    title: str
    description: str
    depends_on: list[str] = Field(default_factory=list)
    target_files: list[str] = Field(default_factory=list)
    test_files: list[str] = Field(default_factory=list)
    supplemental_test_files: list[str] = Field(default_factory=list)
    must_reuse: list[str] = Field(default_factory=list)
    context_refs: ContextRefs = Field(default_factory=ContextRefs)
    interface_contracts: list[InterfaceContract] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    execution_notes: list[str] = Field(default_factory=list)
    touches_public_api: bool = False
    risk_tagged: bool = False

    # Orchestrator-managed runtime state
    status: NodeStatus = "pending"
    fix_rounds: int = 0
    locked_test_files: list[str] = Field(default_factory=list)
    debug_test_files: list[str] = Field(default_factory=list)
    last_coder_summary: str = ""
    last_tester_summary: str = ""
    next_role: Literal["coder", "tester"] = "coder"
    resume_stage: Literal["coder", "tester", "critic"] = "coder"
    external_repair_validation: bool = False
    retry_active: bool = False
    retry_checkpoint_base_sha: str | None = None
    # Last delivery rejection: inputs key + verdict, so an identical re-review is skipped.
    last_delivery_rejection: dict[str, str] = Field(default_factory=dict)
    external_test_digests: dict[str, str] = Field(default_factory=dict)
    verification_evidence: dict[str, Any] = Field(default_factory=dict)
    last_failure: NodeFailureRecord | None = None
    failure_history: list[NodeFailureRecord] = Field(default_factory=list)
    commit_sha: str | None = None


class CheckpointRecord(BaseModel):
    """Git-bound checkpoint linking state.json snapshots to exact commit SHAs."""

    checkpoint_id: str = Field(default_factory=lambda: f"ckpt_{uuid.uuid4().hex[:10]}")
    timestamp: str = Field(default_factory=_utc_now)
    git_commit_sha: str
    node_id: str | None = None
    label: str
    replan_index: int = 0


class ReplanRecord(BaseModel):
    """Audit trail whenever a circuit breaker or rejection triggers Architect replanning."""

    replan_index: int = Field(ge=1)
    timestamp: str = Field(default_factory=_utc_now)
    triggered_by_node_id: str | None = None
    reason: str
    breaker_reason: str | None = None
    fingerprint_id: str | None = None
    rollback_to_sha: str
    evidence: str = ""


class ApprovalDecision(BaseModel):
    """Result of a human/Critic approval checkpoint (WAIT_FOR_APPROVAL or amendment)."""

    decision: Literal["approved", "rejected", "pending"]
    note: str = ""
    decided_by: str = "human"


class DifficultyAssessment(BaseModel):
    """Structured triage assessment selecting the execution & review topology tier."""

    mode: TopologyMode = "auto"
    deterministic_floor: TopologyTier = "L1"
    llm_suggested_tier: TopologyTier | None = None
    tier: TopologyTier = "L2"
    estimated_files: int = Field(default=1, ge=0)
    parallelizable_parts: int = Field(default=1, ge=1)
    sequential_reasoning: bool = False
    ambiguity: Literal["low", "medium", "high"] = "low"
    touches_public_api: bool = False
    risk_flags: list[str] = Field(default_factory=list)
    localized_files: list[str] = Field(default_factory=list)
    localized_test_files: list[str] = Field(default_factory=list)
    rationale: str = ""


class TopologyEscalationRecord(BaseModel):
    """Audit record when runtime friction upgrades remaining nodes to a stricter tier."""

    timestamp: str = Field(default_factory=_utc_now)
    from_tier: TopologyTier
    to_tier: TopologyTier
    trigger: str
    node_id: str | None = None
    reason: str = ""


class DebateDisputeItem(BaseModel):
    """Side-by-side record of a Critic Blocker, Architect disposition, and Arbiter ruling."""

    finding_id: str
    node_id: str | None = None
    category: str = ""
    location: str = ""
    critic_claim: str
    critic_counterexample: str = ""
    critic_evidence: str = ""
    architect_disposition: DispositionAction
    rebuttal_reason: RebuttalReason = "none"
    architect_rationale: str = ""
    architect_evidence: str = ""
    arbiter_ruling: Literal["sustain_architect", "sustain_critic", "not_invoked"] = "not_invoked"
    arbiter_rationale: str = ""


class DebateRoundRecord(BaseModel):
    """Record of one Architect vs Critic red-team review round."""

    round_num: int = Field(ge=1)
    timestamp: str = Field(default_factory=_utc_now)
    approved: bool
    blocker_count: int = 0
    major_count: int = 0
    minor_count: int = 0
    downgraded_blocker_count: int = 0
    accepted_patch_count: int = 0
    accepted_note_count: int = 0
    rebutted_count: int = 0
    arbiter_invoked: bool = False
    arbiter_sustained_critic_count: int = 0
    summary: str = ""
    blocker_details: list[str] = Field(default_factory=list)
    disputes: list[DebateDisputeItem] = Field(default_factory=list)


class ProjectState(BaseModel):
    """Shared blackboard projected cleanly to each role; persisted atomically to state.json."""

    schema_version: str = "0.3.0"
    run_id: str = Field(default_factory=lambda: f"run_{uuid.uuid4().hex[:12]}")
    goal: str
    workspace_root: str
    status: PipelineStatus = "initialized"
    created_at: str = Field(default_factory=_utc_now)
    updated_at: str = Field(default_factory=_utc_now)

    # Git transaction anchors
    baseline_commit_sha: str | None = None
    last_good_commit_sha: str | None = None
    checkpoints: list[CheckpointRecord] = Field(default_factory=list)

    # Topology & triage metadata
    topology_mode: TopologyMode = "auto"
    active_tier: TopologyTier | None = None
    difficulty_assessment: DifficultyAssessment | None = None
    topology_escalations: list[TopologyEscalationRecord] = Field(default_factory=list)

    # Plan & DAG execution state
    plan_summary: str = ""
    plan_approved: bool = False
    nodes: dict[str, TaskNode] = Field(default_factory=dict)
    execution_order: list[str] = Field(default_factory=list)
    current_node_id: str | None = None

    # Debate, replan, amendment, librarian, escalation & cost metadata
    debate_history: list[DebateRoundRecord] = Field(default_factory=list)
    pending_disputes: list[DebateDisputeItem] = Field(default_factory=list)
    replan_count: int = 0
    max_replans: int = 2
    replan_history: list[ReplanRecord] = Field(default_factory=list)
    amendment_requests: list[ContractAmendmentRequest] = Field(default_factory=list)
    dependency_requests: list[DependencyRequest] = Field(default_factory=list)
    librarian_summary: str | None = None
    escalation_summary: str | None = None
    cost_summary: dict[str, Any] = Field(default_factory=dict)

    def touch(self) -> None:
        self.updated_at = _utc_now()

    def record_checkpoint(
        self,
        *,
        git_commit_sha: str,
        label: str,
        node_id: str | None = None,
    ) -> CheckpointRecord:
        """Bind a verified Git commit SHA to state history and advance last_good_commit_sha."""
        ckpt = CheckpointRecord(
            git_commit_sha=git_commit_sha,
            node_id=node_id,
            label=label,
            replan_index=self.replan_count,
        )
        self.checkpoints.append(ckpt)
        if self.baseline_commit_sha is None:
            self.baseline_commit_sha = git_commit_sha
        self.last_good_commit_sha = git_commit_sha
        self.touch()
        return ckpt

    def apply_plan(
        self,
        *,
        summary: str,
        nodes: list[TaskNode],
        execution_order: list[str],
        keep_completed: bool = True,
    ) -> None:
        """Install a validated DAG plan while optionally retaining completed upstream nodes."""
        preserved: dict[str, TaskNode] = {}
        preserved_order: list[str] = []
        if keep_completed:
            for nid in self.execution_order:
                existing = self.nodes.get(nid)
                if existing is not None and existing.status == "completed":
                    preserved[nid] = existing
                    preserved_order.append(nid)

        merged_nodes: dict[str, TaskNode] = dict(preserved)
        merged_order: list[str] = list(preserved_order)

        for node in nodes:
            if node.id in preserved:
                continue
            merged_nodes[node.id] = node
        for nid in execution_order:
            if nid not in merged_order and nid in merged_nodes:
                merged_order.append(nid)

        self.plan_summary = summary
        self.nodes = merged_nodes
        self.execution_order = merged_order
        self.touch()

    def completed_node_ids(self) -> list[str]:
        return [
            nid
            for nid in self.execution_order
            if nid in self.nodes and self.nodes[nid].status == "completed"
        ]

    def pending_amendments(self) -> list[ContractAmendmentRequest]:
        return [req for req in self.amendment_requests if req.status == "pending"]

    def pending_dependency_requests(self) -> list[DependencyRequest]:
        return [req for req in self.dependency_requests if req.status == "pending"]

    def approved_amendment_files(self, node_id: str) -> set[str]:
        files: set[str] = set()
        for req in self.amendment_requests:
            if req.node_id == node_id and req.status == "approved" and not req.applied:
                files.update(req.target_test_files)
        return files

    def save(self, path: str | Path) -> Path:
        """Atomically persist ProjectState to state.json."""
        with _STATE_IO_LOCK:
            self.touch()
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = self.model_dump_json(indent=2)
            fd, tmp_name = tempfile.mkstemp(prefix=".state_", suffix=".tmp", dir=str(target.parent))
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(payload.encode("utf-8"))
                _replace_state_atomically(tmp_name, target)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        return target

    @classmethod
    def load(cls, path: str | Path) -> ProjectState:
        """Restore ProjectState from a persisted state.json file."""
        target = Path(path)
        with _STATE_IO_LOCK:
            for attempt in range(len(_REPLACE_RETRY_DELAYS) + 1):
                try:
                    raw = target.read_text(encoding="utf-8")
                    break
                except OSError as exc:
                    # Another process (e.g. the dashboard) may be replacing the file right now.
                    if getattr(exc, "winerror", None) not in {5, 32, 33} or attempt == len(
                        _REPLACE_RETRY_DELAYS
                    ):
                        raise
                    time.sleep(_REPLACE_RETRY_DELAYS[attempt])
        return cls.model_validate_json(raw)
