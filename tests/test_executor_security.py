"""Security & engineering guardrail tests for LocalExecutor (Phase 1 moat)."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.schemas import ExecutorPolicy


def _init_git_repo(repo_dir: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "TestUser"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "test@local"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
    )
    (repo_dir / "src").mkdir(exist_ok=True)
    (repo_dir / "tests").mkdir(exist_ok=True)
    (repo_dir / "src" / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (repo_dir / "tests" / "test_app.py").write_text(
        "def test_add():\n    assert 1 + 1 == 2\n", encoding="utf-8"
    )
    subprocess.run(["git", "add", "-A"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "initial commit"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
    )


def _is_pid_alive(pid: int) -> bool:
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == STILL_ACTIVE
            return False
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def test_path_traversal_and_read_denylist(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    outside = tmp_path / "secret_outside.txt"
    outside.write_text("TOP SECRET OUTSIDE", encoding="utf-8")

    (ws / ".env").write_text("OPENAI_API_KEY=sk-proj-1234567890abcdefghij", encoding="utf-8")
    (ws / "secrets").mkdir()
    (ws / "secrets" / "prod.key").write_text("PRIVATE KEY DATA", encoding="utf-8")
    (ws / "src").mkdir()
    (ws / "src" / "main.py").write_text("VALUE = 42\n", encoding="utf-8")

    ex = LocalExecutor(ws, policy=ExecutorPolicy.for_role("coder"))

    # Path traversal blocked on read and write
    assert not ex.read_file("../secret_outside.txt").ok
    assert not ex.read_file(str(outside)).ok
    assert not ex.create_file("../escape.py", "bad").ok

    # Protected credentials blocked on read, list_dir, and ripgrep_search
    assert not ex.read_file(".env").ok
    assert not ex.read_file("secrets/prod.key").ok
    list_res = ex.list_dir(".", max_depth=3)
    assert list_res.ok
    assert ".env" not in list_res.output
    assert "prod.key" not in list_res.output

    search_res = ex.ripgrep_search("sk-proj|PRIVATE KEY|VALUE")
    assert search_res.ok
    assert "VALUE = 42" in search_res.output
    assert "sk-proj" not in search_res.output
    assert "PRIVATE KEY" not in search_res.output


def test_role_write_allowlist_and_target_files_lock(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "src" / "b.py").write_text("y = 2\n", encoding="utf-8")
    (tmp_path / "tests" / "test_a.py").write_text("assert True\n", encoding="utf-8")

    # Coder with target_files lock
    coder = LocalExecutor(
        tmp_path, policy=ExecutorPolicy.for_role("coder", target_files=["src/a.py"])
    )
    assert coder.search_and_replace("src/a.py", "x = 1", "x = 10").ok
    assert not coder.search_and_replace("src/b.py", "y = 2", "y = 20").ok
    assert not coder.search_and_replace("tests/test_a.py", "True", "False").ok
    assert not coder.create_file("tests/cheat.py", "pass").ok

    # Architect is read-only and has no shell tool
    arch = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("architect"))
    arch_tool_names = {t.name for t in arch.get_tool_definitions()}
    assert arch_tool_names == {"read_file", "list_dir", "ripgrep_search"}
    assert not arch.dispatch("run_shell", {"command": "echo hi"}).ok
    assert not arch.dispatch("create_file", {"path": "src/new.py", "content": "x=1"}).ok


def test_search_and_replace_preserves_crlf_and_lf_and_uniqueness(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    crlf_file = src / "win.py"
    lf_file = src / "unix.py"

    crlf_file.write_bytes(b"def greet():\r\n    return 'hi'\r\n")
    lf_file.write_bytes(b"def greet():\n    return 'hi'\n")

    ex = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("coder"))

    r1 = ex.search_and_replace("src/win.py", "return 'hi'", "return 'hello'")
    assert r1.ok
    assert crlf_file.read_bytes() == b"def greet():\r\n    return 'hello'\r\n"

    r2 = ex.search_and_replace("src/unix.py", "return 'hi'", "return 'hello'")
    assert r2.ok
    assert lf_file.read_bytes() == b"def greet():\n    return 'hello'\n"

    # Ambiguous match rejected with line numbers
    dup = src / "dup.py"
    dup.write_text("x = 1\ny = 2\nx = 1\n", encoding="utf-8")
    r_dup = ex.search_and_replace("src/dup.py", "x = 1", "x = 9")
    assert not r_dup.ok
    assert "matched 2 times" in (r_dup.error or "")

    # Missing match returns anchor hint
    r_miss = ex.search_and_replace("src/win.py", "def greet():\n    return 'NOPE'", "x")
    assert not r_miss.ok
    assert "Nearest anchor match" in r_miss.output


def test_controlled_overwrite_escape_hatch(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    big_file = src / "big.py"
    big_file.write_text("\n".join(f"line_{i} = {i}" for i in range(200)) + "\n", encoding="utf-8")
    small_file = src / "small.py"
    small_file.write_text("a = 1\n", encoding="utf-8")

    ex = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("coder"))

    # Small file allowed immediately
    assert ex.overwrite_file("src/small.py", "a = 2\n", reason="small refactor").ok

    # Large file blocked before 2 failed search_and_replace attempts
    assert not ex.overwrite_file("src/big.py", "rewritten = True\n").ok
    assert not ex.search_and_replace("src/big.py", "NONEXISTENT_1", "x").ok
    assert not ex.overwrite_file("src/big.py", "rewritten = True\n").ok
    assert not ex.search_and_replace("src/big.py", "NONEXISTENT_2", "x").ok

    # Unlocked after 2 consecutive failures
    assert ex.overwrite_file("src/big.py", "rewritten = True\n", reason="fallback").ok
    assert big_file.read_text(encoding="utf-8") == "rewritten = True\n"


def test_shell_env_isolation_secret_scrubbing_and_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_host_secret = "sk-proj-HOSTSECRET999999888877776666"
    monkeypatch.setenv("OPENAI_API_KEY", fake_host_secret)

    ex = LocalExecutor(
        tmp_path,
        policy=ExecutorPolicy(
            role="coder",
            write_allowlist=["src"],
            max_output_chars=500,
            head_chars=150,
            tail_chars=150,
        ),
        log_dir=tmp_path / "logs",
    )

    # 1. Verify host API key is NEVER inherited by child shell process, and CI=true is injected
    cmd = f'"{sys.executable}" -c "import os; print(os.environ.get(\'OPENAI_API_KEY\'), os.environ.get(\'CI\'))"'
    res_env = ex.run_shell(cmd)
    assert res_env.ok
    assert "None true" in res_env.output
    assert fake_host_secret not in res_env.output

    # 2. Verify secrets printed by a command are redacted in BOTH output AND persisted log file
    leak_cmd = (
        f'"{sys.executable}" -c '
        '"print(\'leak1=sk-ant-abcdef12345678901234567890\'); '
        'print(\'MY_API_KEY=supersecretvalue999\'); '
        'print(\'A\' * 2000)"'
    )
    res_leak = ex.run_shell(leak_cmd)
    assert res_leak.ok
    assert res_leak.truncated is True
    assert res_leak.log_path is not None
    assert "sk-ant-abcdef" not in res_leak.output
    assert "supersecretvalue999" not in res_leak.output
    assert "[REDACTED" in res_leak.output

    full_log = Path(res_leak.log_path).read_text(encoding="utf-8")
    assert "sk-ant-abcdef" not in full_log
    assert "supersecretvalue999" not in full_log
    assert "A" * 1000 in full_log


def test_shell_timeout_kills_windows_process_tree(tmp_path: Path) -> None:
    """Spawn parent -> sleeping child process; verify timeout kills BOTH without orphan leak."""
    pid_file = tmp_path / "child.pid"
    launcher = tmp_path / "spawn_tree.py"
    launcher.write_text(
        "import subprocess, sys, time\n"
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )

    ex = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("coder"), log_dir=tmp_path / "logs")
    res = ex.run_shell(f'"{sys.executable}" "{launcher}"', timeout_sec=1.5)

    assert not res.ok
    assert res.metadata.get("timed_out") is True
    assert pid_file.is_file(), "Child process did not start before timeout."

    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    # Give OS a short moment to reap handle table
    deadline = time.time() + 3.0
    while _is_pid_alive(child_pid) and time.time() < deadline:
        time.sleep(0.1)

    assert not _is_pid_alive(child_pid), f"Orphan child PID {child_pid} survived timeout!"


def test_git_audit_catches_shell_test_tampering_and_snapshot_rollback(tmp_path: Path) -> None:
    _init_git_repo(tmp_path)
    ex = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("coder"), log_dir=tmp_path / "logs")

    # Take clean checkpoint snapshot
    snap = ex.git_snapshot("baseline")
    assert snap.ok
    baseline_sha = snap.metadata["commit_sha"]

    # Simulate a rogue Coder using run_shell to tamper with tests/
    tamper_cmd = (
        f'"{sys.executable}" -c '
        '"open(\'tests/test_app.py\', \'w\').write(\'CHEATED\'); '
        'open(\'tests/rogue_test.py\', \'w\').write(\'pass\'); '
        'open(\'src/app.py\', \'a\').write(\'# legit edit\\n\')"'
    )
    assert ex.run_shell(tamper_cmd).ok

    # Deterministic Git audit detects & reverts tests/ while keeping legit src/app.py change
    audit = ex.git_audit_changed_files(enforce_restore_forbidden=True)
    assert not audit.ok
    assert "tests/test_app.py" in (audit.error or "")
    assert "tests/rogue_test.py" in (audit.error or "")
    assert "assert 1 + 1 == 2" in (tmp_path / "tests" / "test_app.py").read_text(encoding="utf-8")
    assert not (tmp_path / "tests" / "rogue_test.py").exists()
    assert "# legit edit" in (tmp_path / "src" / "app.py").read_text(encoding="utf-8")

    # Now rollback to baseline_sha cleanly reverts src/app.py as well
    rb = ex.git_rollback(baseline_sha)
    assert rb.ok
    assert "# legit edit" not in (tmp_path / "src" / "app.py").read_text(encoding="utf-8")
