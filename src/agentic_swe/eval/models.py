"""Strongly typed schemas for Golden Task evaluation and event-log replay (Phase 4)."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, Field


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


class GoldenTask(BaseModel):
    """Self-contained benchmark task with seed files and held-out grading tests."""

    task_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    goal: str = Field(..., min_length=1)
    setup_files: dict[str, str] = Field(default_factory=dict)
    eval_tests: dict[str, str] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    budget_usd: float = Field(default=1.0, gt=0.0)
    max_fix_rounds: int = Field(default=4, ge=1)


class TaskEvalResult(BaseModel):
    """Per-task grading outcome emitted by EvalHarness."""

    task_id: str
    title: str
    passed: bool
    pipeline_status: str
    eval_gate_passed: bool
    rounds: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    tool_error_rate: float = 0.0
    truncation_count: int = 0
    redundant_read_count: int = 0
    circuit_breaker_tripped: bool = False
    replan_count: int = 0
    audit_violations: int = 0
    cost_usd: float = 0.0
    cache_hit_rate: float = 0.0
    duration_sec: float = 0.0
    events_path: str = ""
    error_fingerprints: list[str] = Field(default_factory=list)
    failure_reason: str | None = None


class EvalComparison(BaseModel):
    """Quantified regression/improvement delta between two EvalSummaryReport runs."""

    baseline_label: str
    candidate_label: str
    delta_pass_at_1: float
    delta_avg_cost_usd: float
    delta_avg_rounds: float
    delta_breaker_rate: float
    delta_tool_error_rate: float
    improvements: list[str] = Field(default_factory=list)
    regressions: list[str] = Field(default_factory=list)


class EvalSummaryReport(BaseModel):
    """Aggregate benchmark report tracking Pass@1, cost, breaker rate, and failure clusters."""

    suite_name: str = "golden_default"
    run_label: str = "eval"
    timestamp: str = Field(default_factory=_utc_now)
    total_tasks: int = 0
    passed_tasks: int = 0
    pass_at_1: float = 0.0
    avg_rounds: float = 0.0
    avg_llm_calls: float = 0.0
    avg_cost_usd: float = 0.0
    total_cost_usd: float = 0.0
    cost_per_pass_usd: float | None = None
    circuit_breaker_rate: float = 0.0
    tool_error_rate: float = 0.0
    total_truncations: int = 0
    total_redundant_reads: int = 0
    avg_cache_hit_rate: float = 0.0
    top_error_fingerprints: dict[str, int] = Field(default_factory=dict)
    results: list[TaskEvalResult] = Field(default_factory=list)

    def compare(self, baseline: EvalSummaryReport) -> EvalComparison:
        base_map = {r.task_id: r.passed for r in baseline.results}
        cand_map = {r.task_id: r.passed for r in self.results}
        shared = sorted(set(base_map) & set(cand_map))
        improvements = [tid for tid in shared if not base_map[tid] and cand_map[tid]]
        regressions = [tid for tid in shared if base_map[tid] and not cand_map[tid]]

        return EvalComparison(
            baseline_label=baseline.run_label,
            candidate_label=self.run_label,
            delta_pass_at_1=round(self.pass_at_1 - baseline.pass_at_1, 4),
            delta_avg_cost_usd=round(self.avg_cost_usd - baseline.avg_cost_usd, 6),
            delta_avg_rounds=round(self.avg_rounds - baseline.avg_rounds, 3),
            delta_breaker_rate=round(self.circuit_breaker_rate - baseline.circuit_breaker_rate, 4),
            delta_tool_error_rate=round(self.tool_error_rate - baseline.tool_error_rate, 4),
            improvements=improvements,
            regressions=regressions,
        )

    def to_markdown(self) -> str:
        lines: list[str] = [
            f"# Eval Harness Report — {self.suite_name} (`{self.run_label}`)",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Pass@1 | **{self.pass_at_1 * 100:.1f}%** ({self.passed_tasks}/{self.total_tasks}) |",
            f"| Avg Rounds / Task | {self.avg_rounds:.2f} |",
            f"| Avg LLM Calls / Task | {self.avg_llm_calls:.2f} |",
            f"| Avg Cost / Task | ${self.avg_cost_usd:.4f} (Total: ${self.total_cost_usd:.4f}) |",
            f"| Cost / Passed Task | {f'${self.cost_per_pass_usd:.4f}' if self.cost_per_pass_usd is not None else 'N/A'} |",
            f"| Avg Cache Hit Rate | {self.avg_cache_hit_rate * 100:.1f}% |",
            f"| Circuit Breaker Rate | {self.circuit_breaker_rate * 100:.1f}% |",
            f"| Tool Error Rate | {self.tool_error_rate * 100:.1f}% |",
            f"| Truncations / Redundant Reads | {self.total_truncations} / {self.total_redundant_reads} |",
            "",
            "## Task Breakdown",
            "",
            "| Task ID | Pass | Pipeline | Rounds | Cost (USD) | Breaker | Note |",
            "| :--- | :---: | :--- | :---: | :---: | :---: | :--- |",
        ]
        for r in self.results:
            icon = "PASS" if r.passed else "FAIL"
            brk = "YES" if r.circuit_breaker_tripped else "no"
            note = (r.failure_reason or "ok")[:80].replace("\n", " ")
            lines.append(
                f"| `{r.task_id}` | {icon} | `{r.pipeline_status}` | {r.rounds} | "
                f"${r.cost_usd:.4f} | {brk} | {note} |"
            )
        return "\n".join(lines) + "\n"


class RunReplayMetrics(BaseModel):
    """Offline diagnostic metrics reconstructed strictly from one events.jsonl file."""

    run_id: str
    events_path: str
    final_status: str = "unknown"
    total_events: int = 0
    llm_calls: int = 0
    total_cost_usd: float = 0.0
    cache_hit_rate: float = 0.0
    nodes_started: int = 0
    nodes_completed: int = 0
    nodes_failed: int = 0
    circuit_breaker_trips: int = 0
    replan_count: int = 0
    audit_violations: int = 0
    worktree_conflicts: int = 0
    tool_calls_reported: int = 0
    tool_errors_reported: int = 0
    truncation_count: int = 0
    redundant_read_count: int = 0
    error_fingerprints: dict[str, int] = Field(default_factory=dict)
    duration_sec: float = 0.0


class ReplayAggregateReport(BaseModel):
    """Aggregate offline analytics across a directory of recorded runs."""

    runs_analyzed: int = 0
    completion_rate: float = 0.0
    avg_cost_usd: float = 0.0
    avg_cache_hit_rate: float = 0.0
    breaker_trip_rate: float = 0.0
    total_audit_violations: int = 0
    top_error_fingerprints: dict[str, int] = Field(default_factory=dict)
    runs: list[RunReplayMetrics] = Field(default_factory=list)
