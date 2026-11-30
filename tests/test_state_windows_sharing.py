"""Regression tests for Windows sharing conflicts during atomic state saves."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest

import agentic_swe.core.state as state_module
from agentic_swe.core.state import ProjectState


def _state() -> ProjectState:
    return ProjectState(goal="test", workspace_root="test")


def _windows_error(code: int) -> PermissionError:
    exc = PermissionError("simulated sharing conflict")
    exc.winerror = code
    return exc


@pytest.mark.parametrize("code", [5, 32, 33])
def test_save_retries_transient_windows_replace_failures(
    tmp_path: Path, monkeypatch, code: int
) -> None:
    target = tmp_path / "state.json"
    state = _state()
    state.save(target)
    state.goal = "updated"
    real_replace = os.replace
    attempts = []

    def replace(src, dst):
        attempts.append(1)
        if len(attempts) < 4:
            raise _windows_error(code)
        real_replace(src, dst)

    monkeypatch.setattr(state_module.os, "replace", replace)
    monkeypatch.setattr(state_module.time, "sleep", lambda _: None)
    state.save(target)
    assert len(attempts) == 4
    assert ProjectState.load(target).goal == "updated"
    assert not list(tmp_path.glob(".state_*.tmp"))


def test_persistent_replace_error_preserves_original_state(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "state.json"
    state = _state()
    state.save(target)
    state.goal = "not saved"
    attempts = []

    def replace(src, dst):
        attempts.append(1)
        raise _windows_error(5)

    monkeypatch.setattr(state_module.os, "replace", replace)
    monkeypatch.setattr(state_module.time, "sleep", lambda _: None)
    with pytest.raises(PermissionError):
        state.save(target)
    assert len(attempts) == len(state_module._REPLACE_RETRY_DELAYS) + 1
    assert ProjectState.load(target).goal == "test"
    assert not list(tmp_path.glob(".state_*.tmp"))


def test_other_replace_errors_are_not_retried(tmp_path: Path, monkeypatch) -> None:
    attempts = []

    def replace(src, dst):
        attempts.append(1)
        raise OSError("different error")

    monkeypatch.setattr(state_module.os, "replace", replace)
    with pytest.raises(OSError, match="different error"):
        _state().save(tmp_path / "state.json")
    assert len(attempts) == 1
    assert not list(tmp_path.glob(".state_*.tmp"))


@pytest.mark.skipif(os.name != "nt", reason="Windows file sharing behavior")
def test_external_reader_temporarily_blocks_replace_on_windows(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "state.json"
    state = _state()
    state.save(target)
    real_replace = os.replace
    attempts = []

    def replace(src, dst):
        attempts.append(1)
        real_replace(src, dst)

    monkeypatch.setattr(state_module.os, "replace", replace)
    ready = threading.Event()
    release = threading.Event()

    def reader() -> None:
        with target.open("rb"):
            ready.set()
            release.wait(timeout=2)

    thread = threading.Thread(target=reader)
    thread.start()
    assert ready.wait(timeout=2)
    timer = threading.Timer(0.2, release.set)
    timer.start()
    try:
        state.goal = "saved after reader released"
        state.save(target)
    finally:
        release.set()
        timer.join(timeout=2)
        thread.join(timeout=2)
    assert ProjectState.load(target).goal == "saved after reader released"
    assert len(attempts) > 1


def test_concurrent_in_process_read_and_save_are_serialized(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "state.json"
    state = _state()
    state.save(target)
    real_read = Path.read_text
    reading = threading.Event()
    release = threading.Event()
    saved = threading.Event()

    def slow_read(path, *args, **kwargs):
        if path == target:
            reading.set()
            assert release.wait(timeout=3)
        return real_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", slow_read)
    reader = threading.Thread(target=lambda: ProjectState.load(target))
    reader.start()
    assert reading.wait(timeout=2)
    state.goal = "updated"
    writer = threading.Thread(target=lambda: (state.save(target), saved.set()))
    writer.start()
    try:
        assert not saved.wait(timeout=0.1)
    finally:
        release.set()
        reader.join(timeout=3)
        writer.join(timeout=3)
    assert saved.is_set()
    assert ProjectState.load(target).goal == "updated"
