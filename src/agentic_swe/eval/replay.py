"""Offline EventReplayAnalyzer for reconstructing metrics and failure clusters from events.jsonl."""

from __future__ import annotations

import os
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from agentic_swe.core.event_bus import EventBus
from agentic_swe.eval.models import ReplayAggregateReport, RunReplayMetrics

_READ_CALL_RE = re.compile(r"^read_file\((.+)\)$")


def _parse_ts(ts: str) -> datetime | None:
    try:
        cleaned = ts.strip()
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        dt = datetime.fromisoformat(cleaned)
        return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


class EventReplayAnalyzer:
    """Replays persisted `events.jsonl` streams without invoking any LLM."""

    @classmethod
    def replay_file(cls, events_path: str | Path) -> RunReplayMetrics:
        path = Path(events_path).resolve()
        events = EventBus.read_events(path)
        if not events:
            return RunReplayMetrics(run_id="empty", events_path=str(path))

        run_id = events[0].run_id
        final_status = "in_progress"
        llm_calls = 0
        total_cost = 0.0
        in_tok = 0
        cache_read = 0
        cache_write = 0
        nodes_started = 0
        nodes_completed = 0
        nodes_failed = 0
        breaker_trips = 0
        replans = 0
        audit_violations = 0
        worktree_conflicts = 0
        tool_calls_reported = 0
        tool_errors_reported = 0
        truncation_count = 0
        redundant_read_count = 0
        seen_reads: set[tuple[str, str, str]] = set()
        fp_counter: Counter[str] = Counter()

        for ev in events:
            et = ev.event_type
            if et == "PIPELINE_COMPLETED":
                final_status = "completed"
            elif et == "PIPELINE_ESCALATED":
                final_status = "escalated"
            elif et == "PIPELINE_ABORTED":
                final_status = "aborted"
            elif et == "PIPELINE_PAUSED":
                final_status = "paused"
            elif et == "WAIT_FOR_APPROVAL":
                final_status = "waiting_for_approval"
            elif et == "COST_TICK":
                llm_calls += 1
                total_cost += float(ev.cost_usd or 0.0)
                toks = ev.tokens or {}
                in_tok += int(toks.get("input", 0))
                cache_read += int(toks.get("cache_read", 0))
                cache_write += int(toks.get("cache_write", 0))
            elif et == "AGENT_STEP":
                stop_reason = str(ev.data.get("stop_reason") or "").lower()
                if stop_reason in ("length", "max_tokens"):
                    truncation_count += 1
                tools_called = ev.data.get("tools_called")
                if isinstance(tools_called, list):
                    for label in tools_called:
                        m = _READ_CALL_RE.match(str(label).strip())
                        if m:
                            key = (ev.role or "", ev.node_id or "", m.group(1).strip())
                            if key in seen_reads:
                                redundant_read_count += 1
                            else:
                                seen_reads.add(key)
            elif et == "NODE_STARTED":
                nodes_started += 1
            elif et == "NODE_COMPLETED":
                nodes_completed += 1
            elif et == "NODE_FAILED":
                nodes_failed += 1
            elif et == "CIRCUIT_BREAKER_TRIPPED":
                breaker_trips += 1
            elif et == "REPLAN_TRIGGERED":
                replans += 1
            elif et == "AUDIT_VIOLATION":
                audit_violations += 1
            elif et == "WORKTREE_CONFLICT":
                worktree_conflicts += 1
            elif et == "CODER_FINISHED":
                tool_calls_reported += int(ev.data.get("tool_calls", 0))
            elif et == "ERROR_FINGERPRINT":
                fp = str(ev.data.get("fingerprint_id") or "")
                if fp:
                    fp_counter[fp] += 1

            traces = ev.data.get("tool_traces")
            if isinstance(traces, list):
                for tr in traces:
                    if not isinstance(tr, dict):
                        continue
                    if tr.get("truncated") is True:
                        truncation_count += 1
                    if tr.get("ok") is False:
                        tool_errors_reported += 1

        all_in = in_tok + cache_read + cache_write
        cache_rate = round(cache_read / all_in, 4) if all_in > 0 else 0.0

        t0 = _parse_ts(events[0].timestamp)
        t1 = _parse_ts(events[-1].timestamp)
        duration = max(0.0, (t1 - t0).total_seconds()) if (t0 and t1) else 0.0

        return RunReplayMetrics(
            run_id=run_id,
            events_path=str(path),
            final_status=final_status,
            total_events=len(events),
            llm_calls=llm_calls,
            total_cost_usd=round(total_cost, 6),
            cache_hit_rate=cache_rate,
            nodes_started=nodes_started,
            nodes_completed=nodes_completed,
            nodes_failed=nodes_failed,
            circuit_breaker_trips=breaker_trips,
            replan_count=replans,
            audit_violations=audit_violations,
            worktree_conflicts=worktree_conflicts,
            tool_calls_reported=tool_calls_reported,
            tool_errors_reported=tool_errors_reported,
            truncation_count=truncation_count,
            redundant_read_count=redundant_read_count,
            error_fingerprints=dict(fp_counter.most_common(10)),
            duration_sec=round(duration, 3),
        )

    @classmethod
    def replay_directory(cls, root_dir: str | Path) -> ReplayAggregateReport:
        root = Path(root_dir).resolve()
        if not root.is_dir():
            return ReplayAggregateReport()

        event_files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in (".git", ".venv", "__pycache__")]
            if "events.jsonl" in filenames:
                event_files.append((Path(dirpath) / "events.jsonl").resolve())

        runs = [cls.replay_file(p) for p in sorted(event_files)]
        if not runs:
            return ReplayAggregateReport()

        n = len(runs)
        completed = sum(1 for r in runs if r.final_status == "completed")
        tripped = sum(1 for r in runs if r.circuit_breaker_trips > 0)
        fp_total: Counter[str] = Counter()
        for r in runs:
            fp_total.update(r.error_fingerprints)

        return ReplayAggregateReport(
            runs_analyzed=n,
            completion_rate=round(completed / n, 4),
            avg_cost_usd=round(sum(r.total_cost_usd for r in runs) / n, 6),
            avg_cache_hit_rate=round(sum(r.cache_hit_rate for r in runs) / n, 4),
            breaker_trip_rate=round(tripped / n, 4),
            total_audit_violations=sum(r.audit_violations for r in runs),
            top_error_fingerprints=dict(fp_total.most_common(10)),
            runs=runs,
        )
