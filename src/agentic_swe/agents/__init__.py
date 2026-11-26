"""Agent runtime primitives and Phase 2 role implementations."""

from agentic_swe.agents.architect import ArchitectAgent, ArchitectPlan, TaskNodeSpec
from agentic_swe.agents.base_agent import (
    AgentRunResult,
    AgentStatus,
    BaseAgent,
    SteeringSignal,
    ToolTrace,
)
from agentic_swe.agents.coder import CoderAgent, CoderReport, ContractAmendmentDraft
from agentic_swe.agents.critic import (
    CriticAgent,
    CriticAmendmentVerdict,
    CriticFinding,
    CriticReview,
    CriticSeverity,
)
from agentic_swe.agents.librarian import (
    LibrarianAgent,
    LibrarianDigest,
    LibrarianRunOutcome,
    PreferenceProposalDraft,
    RAGEntryDraft,
)
from agentic_swe.agents.tester import TesterAgent, TesterReport

__all__ = [
    "AgentRunResult",
    "AgentStatus",
    "ArchitectAgent",
    "ArchitectPlan",
    "BaseAgent",
    "CoderAgent",
    "CoderReport",
    "ContractAmendmentDraft",
    "CriticAgent",
    "CriticAmendmentVerdict",
    "CriticFinding",
    "CriticReview",
    "CriticSeverity",
    "LibrarianAgent",
    "LibrarianDigest",
    "LibrarianRunOutcome",
    "PreferenceProposalDraft",
    "RAGEntryDraft",
    "SteeringSignal",
    "TaskNodeSpec",
    "TesterAgent",
    "TesterReport",
    "ToolTrace",
]
