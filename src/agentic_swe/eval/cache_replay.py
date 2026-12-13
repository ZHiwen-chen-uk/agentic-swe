"""Offline prompt-cache replay: compare context-folding policies on recorded agent trajectories.

Record raw transcripts by running any pipeline with ``AGENT_TRANSCRIPT_DIR`` set (see
``BaseAgent``); each file holds the *unfolded*, append-only tail of one agent run. This tool then
replays every step under two request-building policies and measures how much of each request a
provider prompt cache could serve, without any API call:

* ``legacy``  - pre-fix behaviour: folding recomputed every step (the window slides one message
                per step), tools dropped on finalization/repair steps, no tail cache breakpoint.
* ``sticky``  - current behaviour: sticky batched folding, tools kept (``tool_choice="none"``),
                rolling cache breakpoint on the newest tail message.

Two cache models are reported:

* ``auto``      - OpenAI / Gemini / DeepSeek style automatic prefix caching: a request reuses the
                  longest prefix it shares with any earlier request of the same agent run
                  (minimum cacheable prefix ~1024 tokens).
* ``anthropic`` - explicit ``cache_control`` breakpoints: only prefixes ending at a breakpoint
                  of an earlier request are cached; tool_choice changes invalidate message blocks.

Sizes are measured in characters (tokens ~= chars / 4); ratios are unit-free. The trajectory is
held fixed for both policies (counterfactual replay), so differences come only from how the
requests are built.

CLI::

    python -m agentic_swe.eval.cache_replay D:/bench/transcripts [--batch 3]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentic_swe.agents.base_agent import BaseAgent, _FoldState
from agentic_swe.core.llm_router import LLMMessage

MIN_AUTO_PREFIX_CHARS = 4096  # ~1024 tokens: OpenAI/Gemini minimum cacheable prompt
POLICIES = ("legacy", "sticky")


# --------------------------------------------------------------------------- legacy folding
def _legacy_fold(
    tail: list[LLMMessage], keep: int, trigger: int, threshold: int
) -> list[LLMMessage]:
    """Verbatim port of the pre-fix ``BaseAgent._compact_dynamic_tail`` (recomputed per step)."""
    if sum(len(m.content) for m in tail) <= trigger:
        return tail
    tool_indices = [i for i, m in enumerate(tail) if m.role == "tool"]
    if len(tool_indices) <= keep:
        return tail
    protected = set(tool_indices[-keep:])
    return [
        BaseAgent._fold_message(m)
        if m.role == "tool" and i not in protected and len(m.content) > threshold
        else m
        for i, m in enumerate(tail)
    ]


# --------------------------------------------------------------------------- request model
@dataclass
class _Request:
    blocks: list[str]  # serialized prompt blocks in provider order (tools, system, task, ...)
    breakpoints: set[int]  # block indices carrying cache_control
    tool_choice: str

    @property
    def text(self) -> str:
        return "".join(self.blocks)


def _ser(msg: LLMMessage) -> str:
    calls = json.dumps(
        [{"id": tc.id, "name": tc.name, "args": tc.arguments} for tc in msg.tool_calls],
        ensure_ascii=False,
        sort_keys=True,
    )
    return f"<{msg.role}|{msg.tool_call_id or ''}>{msg.content}{calls if msg.tool_calls else ''}"


@dataclass
class _Transcript:
    name: str
    role: str
    system: str
    task: str
    tools_json: str
    keep: int
    trigger: int
    threshold: int
    steps: list[dict[str, Any]] = field(default_factory=list)


def load_transcript(path: Path) -> _Transcript | None:
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not lines or lines[0].get("type") != "start":
        return None
    h = lines[0]
    return _Transcript(
        name=path.stem,
        role=h["role"],
        system=h["system"],
        task=h["task"],
        tools_json=json.dumps(h["tools"], ensure_ascii=False, sort_keys=True),
        keep=int(h["keep_recent_tool_messages"]),
        trigger=int(h["compact_trigger_chars"]),
        threshold=int(h["compact_char_threshold"]),
        steps=[x for x in lines[1:] if x.get("type") == "step"],
    )


def build_requests(tr: _Transcript, policy: str, batch: int) -> list[_Request]:
    agent = BaseAgent.__new__(BaseAgent)  # only folding knobs are needed
    agent.keep_recent_tool_messages = tr.keep
    agent.compact_trigger_chars = tr.trigger
    agent.compact_char_threshold = tr.threshold

    raw: list[LLMMessage] = []
    state = _FoldState()
    out: list[_Request] = []
    for st in tr.steps:
        raw.extend(LLMMessage.model_validate(m) for m in st["new"])
        forbidden = bool(st.get("tools_forbidden"))
        if policy == "legacy":
            tail = _legacy_fold(raw, tr.keep, tr.trigger, tr.threshold)
            tools_block = "" if forbidden else tr.tools_json
            choice = "auto"
        else:
            tail, _ = agent._fold_tail(raw, state, batch_size=batch)
            tools_block = tr.tools_json
            choice = "none" if forbidden else "auto"
        blocks = [tools_block, tr.system, tr.task, *(_ser(m) for m in tail)]
        bps = {0, 1, 2} if tools_block else {1, 2}
        if policy == "sticky" and tail:
            bps.add(len(blocks) - 1)
        if st.get("nudge"):
            blocks.append(f"<user|>{st['nudge']}")
        out.append(_Request(blocks=blocks, breakpoints=bps, tool_choice=choice))
    return out


def _lcp(a: str, b: str) -> int:
    return len(os.path.commonprefix([a, b]))


def _h(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


@dataclass
class Stats:
    requests: int = 0
    prompt_chars: int = 0
    auto_cached: int = 0
    anth_cached: int = 0
    anth_written: int = 0
    prefix_breaks: int = 0  # auto model: request did not extend the previous one

    def add(self, other: Stats) -> None:
        for k in self.__dataclass_fields__:
            setattr(self, k, getattr(self, k) + getattr(other, k))


def measure(reqs: list[_Request]) -> Stats:
    s = Stats()
    seen_texts: list[str] = []
    anth_cache: set[str] = set()  # hashes of prefixes written at breakpoints
    prev_choice: str | None = None
    for r in reqs:
        text = r.text
        s.requests += 1
        s.prompt_chars += len(text)

        # automatic prefix caching (any earlier request of this agent run)
        best = max((_lcp(text, t) for t in seen_texts), default=0)
        if best >= MIN_AUTO_PREFIX_CHARS:
            s.auto_cached += best
        if seen_texts and not text.startswith(seen_texts[-1]):
            s.prefix_breaks += 1
        seen_texts.append(text)

        # explicit breakpoints: read the longest block-boundary prefix written earlier
        bounds: list[int] = []
        acc = 0
        for blk in r.blocks:
            acc += len(blk)
            bounds.append(acc)
        msg_start = bounds[2]  # tools + system + task end
        read = 0
        for end in bounds:
            if end > msg_start and prev_choice is not None and r.tool_choice != prev_choice:
                break  # tool_choice change invalidates message-level cache
            if _h(text[:end]) in anth_cache:
                read = end
        s.anth_cached += read
        last_bp = max(r.breakpoints)
        s.anth_written += max(0, bounds[last_bp] - read)
        for i in r.breakpoints:
            anth_cache.add(_h(text[: bounds[i]]))
        prev_choice = r.tool_choice
    return s


def _pct(a: int, b: int) -> str:
    return f"{a / b:.1%}" if b else "-"


def run(transcript_dir: Path, batch: int) -> str:
    files = sorted(transcript_dir.rglob("*.jsonl"))
    totals = {p: Stats() for p in POLICIES}
    per_role: dict[str, dict[str, Stats]] = {}
    folding_runs = 0
    rows: list[str] = []
    for f in files:
        tr = load_transcript(f)
        if tr is None or not tr.steps:
            continue
        res = {p: measure(build_requests(tr, p, batch)) for p in POLICIES}
        legacy_reqs = build_requests(tr, "legacy", batch)
        folded = any("[COMPACTED" in r.text for r in legacy_reqs)
        folding_runs += folded
        for p in POLICIES:
            totals[p].add(res[p])
            per_role.setdefault(tr.role, {q: Stats() for q in POLICIES})[p].add(res[p])
        if folded:
            lg, sk = res["legacy"], res["sticky"]
            rows.append(
                f"| {tr.name[:48]} | {tr.role} | {lg.requests} | "
                f"{lg.prefix_breaks} → {sk.prefix_breaks} | "
                f"{_pct(lg.auto_cached, lg.prompt_chars)} → {_pct(sk.auto_cached, sk.prompt_chars)} | "
                f"{_pct(lg.anth_cached, lg.prompt_chars)} → {_pct(sk.anth_cached, sk.prompt_chars)} |"
            )

    n = sum(1 for _ in files)
    out = [
        f"# Cache replay ({n} agent runs, {folding_runs} hit the folding threshold, batch={batch})",
        "",
    ]
    out += [
        "## Totals (chars; tokens ≈ chars/4)",
        "",
        "| policy | requests | prompt chars | prefix breaks | auto cached | anthropic cached | anthropic rel. input cost |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in POLICIES:
        t = totals[p]
        # Anthropic billing: base 1.0, cache read 0.1, cache write 1.25
        anth_cost = (
            (t.prompt_chars - t.anth_cached - t.anth_written)
            + 1.25 * t.anth_written
            + 0.1 * t.anth_cached
        )
        out.append(
            f"| {p} | {t.requests} | {t.prompt_chars:,} | {t.prefix_breaks} | "
            f"{_pct(t.auto_cached, t.prompt_chars)} | {_pct(t.anth_cached, t.prompt_chars)} | "
            f"{_pct(int(anth_cost), t.prompt_chars)} |"
        )
    out += [
        "",
        "## Per role (auto cached / anthropic cached)",
        "",
        "| role | legacy | sticky |",
        "|---|---|---|",
    ]
    for role, d in sorted(per_role.items()):
        lg, sk = d["legacy"], d["sticky"]
        out.append(
            f"| {role} | {_pct(lg.auto_cached, lg.prompt_chars)} / {_pct(lg.anth_cached, lg.prompt_chars)} | "
            f"{_pct(sk.auto_cached, sk.prompt_chars)} / {_pct(sk.anth_cached, sk.prompt_chars)} |"
        )
    if rows:
        out += [
            "",
            "## Agent runs that hit the folding threshold (legacy → sticky)",
            "",
            "| run | role | requests | prefix breaks | auto cached | anthropic cached |",
            "|---|---|---|---|---|---|",
            *rows,
        ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agentic_swe.eval.cache_replay")
    ap.add_argument("transcripts", type=Path)
    ap.add_argument("--batch", type=int, default=3, help="sticky policy fold batch size")
    args = ap.parse_args(argv)
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    print(run(args.transcripts, args.batch))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
