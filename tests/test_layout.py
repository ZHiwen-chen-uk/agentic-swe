"""ProjectLayout detection and the write boundaries it drives, on real-world repository shapes."""

from __future__ import annotations

import subprocess
from pathlib import Path

from agentic_swe.agents.architect import ArchitectPlan
from agentic_swe.orchestrator.validators import validate_task_dag
from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.layout import ProjectLayout
from agentic_swe.tools.schemas import ExecutorPolicy


def _touch(root: Path, *rels: str) -> None:
    for rel in rels:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")


def test_empty_and_src_layouts_keep_default(tmp_path: Path) -> None:
    assert ProjectLayout.detect(tmp_path / "missing").is_default
    empty = tmp_path / "empty"
    empty.mkdir()
    assert ProjectLayout.detect(empty).is_default
    src = tmp_path / "srcproj"
    _touch(src, "src/pkg/__init__.py", "tests/test_a.py")
    layout = ProjectLayout.detect(src)
    assert layout.is_default
    assert layout.is_source("src/pkg/a.py") and not layout.is_test("src/pkg/a.py")
    assert layout.is_test("tests/test_a.py") and not layout.is_source("tests/test_a.py")


def test_django_style_flat_layout(tmp_path: Path) -> None:
    _touch(
        tmp_path,
        "django/__init__.py",
        "django/test/__init__.py",
        "django/db/models.py",
        "tests/queries/tests.py",
        "docs/conf.py",
        "setup.py",
    )
    layout = ProjectLayout.detect(tmp_path)
    assert layout.source_roots == ["django"]
    assert layout.test_roots == ["tests"]
    assert not layout.inline_tests
    # django/test is the product's own test framework, not a test file.
    assert layout.is_source("django/test/client.py")
    assert layout.is_test("tests/queries/tests.py")
    assert not layout.is_source("setup.py")


def test_sympy_style_inline_tests(tmp_path: Path) -> None:
    _touch(
        tmp_path,
        "sympy/__init__.py",
        "sympy/core/basic.py",
        "sympy/core/tests/test_basic.py",
        "bin/test",
    )
    layout = ProjectLayout.detect(tmp_path)
    assert layout.source_roots == ["sympy"]
    assert layout.test_roots == []
    assert layout.inline_tests
    assert layout.is_source("sympy/core/basic.py")
    assert layout.is_test("sympy/core/tests/test_basic.py")
    assert layout.is_test("sympy/core/tests/helpers.py")
    assert not layout.is_source("sympy/core/tests/test_basic.py")
    assert "inside the package" in layout.describe()


def test_pytest_and_matplotlib_containers(tmp_path: Path) -> None:
    pytest_repo = tmp_path / "pytest"
    _touch(pytest_repo, "src/_pytest/__init__.py", "src/pytest/__init__.py", "testing/test_x.py")
    layout = ProjectLayout.detect(pytest_repo)
    assert layout.source_roots == ["src"] and layout.test_roots == ["testing"]
    assert layout.is_test("testing/test_x.py") and layout.is_source("src/_pytest/main.py")

    mpl = tmp_path / "mpl"
    _touch(mpl, "lib/matplotlib/__init__.py", "lib/matplotlib/tests/test_axes.py")
    layout = ProjectLayout.detect(mpl)
    assert layout.source_roots == ["lib"] and layout.inline_tests
    assert layout.is_test("lib/matplotlib/tests/test_axes.py")
    assert layout.is_source("lib/matplotlib/axes.py")


def _git_init(root: Path) -> None:
    for args in (
        ["init", "-q"],
        ["config", "user.email", "t@t"],
        ["config", "user.name", "t"],
        ["add", "-A"],
        ["commit", "-qm", "base"],
    ):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def test_executor_roles_follow_inline_layout(tmp_path: Path) -> None:
    _touch(tmp_path, "sympy/__init__.py", "sympy/core/basic.py", "sympy/core/tests/test_basic.py")
    _git_init(tmp_path)
    coder = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("coder"))
    tester = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("tester"))
    assert coder.policy.write_allowlist == ["sympy"]
    assert coder._is_write_allowed("sympy/core/basic.py")[0]
    assert not coder._is_write_allowed("sympy/core/tests/test_basic.py")[0]
    assert tester._is_write_allowed("sympy/core/tests/test_basic.py")[0]
    assert not tester._is_write_allowed("sympy/core/basic.py")[0]


def test_default_layout_executor_unchanged(tmp_path: Path) -> None:
    _touch(tmp_path, "src/pkg/__init__.py", "tests/test_a.py")
    coder = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("coder"))
    assert coder.policy.write_allowlist == ["src"]
    assert coder._is_write_allowed("src/pkg/a.py")[0]
    assert not coder._is_write_allowed("tests/test_a.py")[0]


def _plan(target: str, test: str) -> ArchitectPlan:
    return ArchitectPlan.model_validate(
        {
            "summary": "fix",
            "nodes": [
                {
                    "id": "n1",
                    "title": "t",
                    "description": "d",
                    "target_files": [target],
                    "test_files": [test],
                    "acceptance_criteria": ["works"],
                }
            ],
        }
    )


def test_validator_accepts_repo_layout_paths(tmp_path: Path) -> None:
    _touch(tmp_path, "django/__init__.py", "django/db/models.py", "tests/queries/tests.py")
    ok = validate_task_dag(
        _plan("django/db/models.py", "tests/queries/test_fix.py"), workspace_root=tmp_path
    )
    assert ok.valid, ok.errors
    bad = validate_task_dag(
        _plan("tests/queries/tests.py", "django/db/models.py"), workspace_root=tmp_path
    )
    assert not bad.valid
    assert any("Coder write boundary" in e for e in bad.errors)
    assert any("Tester write boundary" in e for e in bad.errors)
