"""Orchestrator package: DAG validation, gates, serial & parallel worktree pipelines."""

from agentic_swe.orchestrator.gates import (
    GateCheckResult,
    IntegrationGate,
    IntegrationGateConfig,
    IntegrationGateReport,
)
from agentic_swe.orchestrator.parallel_pipeline import (
    ParallelDAGPipeline,
    ParallelPipelineConfig,
    select_conflict_free_wave,
)
from agentic_swe.orchestrator.pipeline import (
    AmendmentApprovalCallback,
    PipelineConfig,
    PipelineResult,
    PlanApprovalCallback,
    SerialPipeline,
)
from agentic_swe.orchestrator.validators import DAGValidationResult, validate_task_dag
from agentic_swe.orchestrator.worktree import MergeResult, WorktreeHandle, WorktreeManager

__all__ = [
    "AmendmentApprovalCallback",
    "DAGValidationResult",
    "GateCheckResult",
    "IntegrationGate",
    "IntegrationGateConfig",
    "IntegrationGateReport",
    "MergeResult",
    "ParallelDAGPipeline",
    "ParallelPipelineConfig",
    "PipelineConfig",
    "PipelineResult",
    "PlanApprovalCallback",
    "SerialPipeline",
    "WorktreeHandle",
    "WorktreeManager",
    "select_conflict_free_wave",
    "validate_task_dag",
]
