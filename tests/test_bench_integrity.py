"""Benchmark integrity: submit the verified diff, and keep agents off the network.

1. When a run went gate-green and then kept editing until it stopped on a red version, the
   green diff is the better submission (the agents' own tests reject the final one).
2. Agents must not fetch the upstream fix or packages; attempts are blocked and audited so a
   reported score can state "0 network attempts" with evidence.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from agentic_swe.eval.swebench import (
    BenchConfig,
    InstanceResult,
    PatchSnapshots,
    bench_pipeline_config,
    build_report,
    choose_submission,
    network_attempts,
)
from agentic_swe.orchestrator.pipeline import PipelineConfig, SerialPipeline
from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.schemas import (
    NETWORK_BLOCK_MARKER,
    ExecutorPolicy,
    validate_shell_command_policy,
)
from tests.test_serial_pipeline import _make_multi_role_router


def _snapshots(*, latest=None, green=None) -> PatchSnapshots:
    snaps = PatchSnapshots(Path("."), "base")
    snaps.latest, snaps.latest_green = latest, green
    return snaps


GREEN = ("diff --git a/pkg/a.py b/pkg/a.py\n+green\n", ["pkg/a.py"])
RED = ("diff --git a/pkg/a.py b/pkg/a.py\n+red\n", ["pkg/a.py"])


@pytest.mark.parametrize(
    ("status", "final", "snaps", "expected"),
    [
        ("completed", RED, _snapshots(green=GREEN), (RED[0], "final")),
        ("escalated", RED, _snapshots(green=GREEN), (GREEN[0], "green_over_final")),
        ("budget_exceeded", RED, _snapshots(green=GREEN), (GREEN[0], "green_over_final")),
        ("escalated", GREEN, _snapshots(green=GREEN), (GREEN[0], "final")),
        ("escalated", ("", []), _snapshots(green=GREEN, latest=RED), (GREEN[0], "green")),
        ("escalated", ("", []), _snapshots(latest=RED), (RED[0], "snapshot")),
        ("escalated", RED, _snapshots(latest=GREEN), (RED[0], "final")),
        ("error", ("", []), _snapshots(), ("", "none")),
    ],
)
def test_choose_submission(status, final, snaps, expected) -> None:
    patch, _files, source = choose_submission(status=status, final=final, snapshots=snaps)
    assert (patch, source) == expected


BLOCKED = [
    "curl -sL https://github.com/django/django/pull/123.diff",
    "wget https://example.com/fix.patch",
    "git clone https://github.com/psf/requests",
    "git -c http.sslVerify=false fetch origin main",
    "python -m pip install requests==2.32",
    "pip download django",
    "uv pip install pytest-xdist",
    "Invoke-WebRequest -Uri https://pypi.org",
]
ALLOWED = [
    "python -m pytest tests/test_fetch.py -q",
    "git diff -- requests/sessions.py",
    "python -c \"import requests; print(requests.Request('GET', 'http://x').prepare().url)\"",
    "python tests/runtests.py --settings=test_sqlite auth_tests.test_validators",
]


def test_network_commands_are_blocked_only_in_benchmark_mode() -> None:
    deny = ExecutorPolicy.for_role("tester").model_copy(update={"deny_network": True})
    allow = ExecutorPolicy.for_role("tester")
    for command in BLOCKED:
        err = validate_shell_command_policy(command, deny)
        assert err and err.startswith(NETWORK_BLOCK_MARKER), command
        assert validate_shell_command_policy(command, allow) is None, command
    for command in ALLOWED:
        assert validate_shell_command_policy(command, deny) is None, command


def test_executor_blocks_audits_and_kills_proxies(tmp_path: Path) -> None:
    ws, logs = tmp_path / "ws", tmp_path / "logs"
    ws.mkdir()
    policy = ExecutorPolicy.for_role("tester").model_copy(update={"deny_network": True})
    ex = LocalExecutor(ws, policy=policy, log_dir=logs)

    res = ex.run_shell("curl -s https://github.com/x/y/pull/1.diff")
    assert not res.ok and NETWORK_BLOCK_MARKER in (res.error or "")
    [entry] = [
        json.loads(x) for x in (logs / "network_audit.jsonl").read_text("utf-8").splitlines()
    ]
    assert entry["role"] == "tester" and "github.com" in entry["command"]

    probe = ex.run_shell(
        f'"{sys.executable}" -c "import os; print(os.environ.get(\'HTTPS_PROXY\'), '
        f"os.environ.get('PIP_NO_INDEX'))\""
    )
    assert probe.ok, probe.error
    assert "http://127.0.0.1:9 1" in probe.output


def test_pipeline_applies_deny_network_to_every_role_executor(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    router, _, _ = _make_multi_role_router(
        architect_responses=[], coder_responses=[], tester_responses=[]
    )
    pipe = SerialPipeline(
        workspace_root=tmp_path,
        router=router,
        run_dir=tmp_path / "run",
        config=PipelineConfig(deny_network=True),
    )
    for role in ("coder", "tester", "critic"):
        ex = pipe._make_role_executor(
            policy=ExecutorPolicy.for_role(role), tool_log_dir=tmp_path / "logs"
        )
        assert ex.policy.deny_network, role
    assert bench_pipeline_config(BenchConfig(out_dir=tmp_path), gate_test_command="x").deny_network


def test_audit_reaches_metrics_and_report(tmp_path: Path) -> None:
    run_dir = tmp_path / "instances" / "a" / "run" / "tool_logs"
    run_dir.mkdir(parents=True)
    (run_dir / "network_audit.jsonl").write_text(
        json.dumps({"role": "coder", "command": "curl https://x"}) + "\n", encoding="utf-8"
    )
    count, commands = network_attempts(tmp_path / "instances" / "a" / "run")
    assert (count, commands) == (1, ["[coder] curl https://x"])

    rows = [
        InstanceResult(
            instance_id="a",
            status="escalated",
            network_blocked=1,
            network_commands=commands,
            patch_source="green_over_final",
        ),
        InstanceResult(instance_id="b", status="completed"),
    ]
    (tmp_path / "metrics.jsonl").write_text(
        "".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8"
    )
    report = build_report(tmp_path)
    assert "1 blocked network attempt(s) in 1 instance(s)" in report
    assert "Gate-green version submitted instead of a later unverified one: 1" in report

    (tmp_path / "metrics.jsonl").write_text(
        InstanceResult(instance_id="b", status="completed").model_dump_json() + "\n",
        encoding="utf-8",
    )
    assert "0 network attempts recorded" in build_report(tmp_path)
