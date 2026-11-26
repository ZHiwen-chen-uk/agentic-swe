"""Eval & Replay Harness package for Pass@1 benchmarking and event-log diagnostics."""

from agentic_swe.eval.golden_tasks import default_golden_tasks
from agentic_swe.eval.harness import EvalHarness
from agentic_swe.eval.models import (
    EvalComparison,
    EvalSummaryReport,
    GoldenTask,
    ReplayAggregateReport,
    RunReplayMetrics,
    TaskEvalResult,
)
from agentic_swe.eval.replay import EventReplayAnalyzer

__all__ = [
    "EvalComparison",
    "EvalHarness",
    "EvalSummaryReport",
    "EventReplayAnalyzer",
    "GoldenTask",
    "ReplayAggregateReport",
    "RunReplayMetrics",
    "TaskEvalResult",
    "default_golden_tasks",
]
