"""Where a repository keeps product code and tests.

The system was built around a ``src/`` + ``tests/`` layout. Real repositories differ: Django
keeps code in ``django/`` and tests in ``tests/``; SymPy, astropy and scikit-learn keep tests
inside the package (``sympy/core/tests/test_x.py``); pytest uses ``src/`` + ``testing/``;
matplotlib uses ``lib/``. ``ProjectLayout`` answers "is this path source or test?" for any of
them, and ``detect`` keeps the historical ``src``/``tests`` default for new or ``src``-style
projects, so existing workspaces behave exactly as before.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, Field

# Directories that are never product code even when they contain ``__init__.py``.
_NON_PRODUCT_DIRS = frozenset(
    {
        "tests",
        "test",
        "testing",
        "docs",
        "doc",
        "scripts",
        "examples",
        "benchmarks",
        "wiki",
        "build",
        "dist",
        "tools",
        "ci",
        "bin",
        "extern",
        "requirements",
    }
)
_NON_PRODUCT_FILES = frozenset({"setup.py", "conftest.py", "noxfile.py", "fabfile.py"})
_SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".tox",
        ".agent_logs",
        ".agent_swe",
    }
)
# Containers that hold packages without being packages themselves (src-layout, matplotlib's lib).
_CONTAINER_DIRS = ("src", "lib")
# Top-level directories that hold a test suite. ``test``/``testing`` *inside* a package are
# product code in real projects (``django/test``, ``sphinx/testing``), so only ``tests`` counts
# as an inline test directory.
_TOP_TEST_DIRS = ("tests", "testing")
_INLINE_TEST_DIR = "tests"


def _norm(rel: str) -> str:
    out = rel.replace("\\", "/").strip()
    while out.startswith("./"):
        out = out[2:]
    return out.strip("/")


def _under(rel: str, root: str) -> bool:
    root = _norm(root)
    return root in ("", ".") or rel == root or rel.startswith(root + "/")


class ProjectLayout(BaseModel):
    """Source/test roots of a workspace, relative POSIX paths."""

    source_roots: list[str] = Field(default_factory=lambda: ["src"])
    test_roots: list[str] = Field(default_factory=lambda: ["tests"])
    # Tests may also live inside source roots (``pkg/sub/tests/test_x.py``).
    inline_tests: bool = False

    @property
    def is_default(self) -> bool:
        return (
            self.source_roots == ["src"] and self.test_roots == ["tests"] and not self.inline_tests
        )

    def is_test(self, rel: str) -> bool:
        rel = _norm(rel)
        if any(_under(rel, r) for r in self.test_roots):
            return True
        if not self.inline_tests or not any(_under(rel, r) for r in self.source_roots):
            return False
        path = PurePosixPath(rel)
        name = path.name
        return (
            _INLINE_TEST_DIR in path.parts[:-1]
            or (name.startswith("test_") and name.endswith(".py"))
            or name.endswith("_test.py")
        )

    def is_source(self, rel: str) -> bool:
        rel = _norm(rel)
        return any(_under(rel, r) for r in self.source_roots) and not self.is_test(rel)

    def scan_roots(self) -> list[str]:
        """Roots holding code or tests (what diffs, manifests and AST checks cover)."""
        return list(dict.fromkeys([*self.source_roots, *self.test_roots]))

    def describe(self) -> str:
        """Prompt text telling agents where code and tests live in this repository."""
        src = ", ".join(f"`{r}/`" if not r.endswith(".py") else f"`{r}`" for r in self.source_roots)
        tests = ", ".join(f"`{r}/`" for r in self.test_roots)
        lines = [
            "## Repository layout (overrides `src/` / `tests/` wording elsewhere in your instructions)",
            (
                f"- Product source roots: {src}. Wherever instructions say `src/`, read these "
                "roots; `target_files` must be paths under them."
            ),
            (
                f"- Test roots: {tests}. Wherever instructions say `tests/`, read these roots; "
                "`test_files` must be test paths."
            ),
        ]
        if self.inline_tests:
            lines.append(
                "- Tests also live inside the package: any path with a `tests/` directory "
                "component, or a `test_*.py` / `*_test.py` file, is a TEST file (Tester only); "
                "everything else under the source roots is product code (Coder only)."
            )
        return "\n".join(lines)

    @classmethod
    def detect(cls, root: str | Path) -> ProjectLayout:
        return _detect_cached(str(Path(root).resolve()))


def _has_python(directory: Path) -> bool:
    try:
        return any(
            (e.is_dir() and (e / "__init__.py").is_file()) or (e.is_file() and e.suffix == ".py")
            for e in directory.iterdir()
        )
    except OSError:
        return False


def _has_inline_tests(root: Path, source_roots: list[str]) -> bool:
    for rel in source_roots:
        base = root / rel
        if not base.is_dir():
            continue
        for _directory, dirs, _files in os.walk(base, followlinks=False):
            dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".")]
            if _INLINE_TEST_DIR in dirs:
                return True
    return False


@lru_cache(maxsize=64)
def _detect_cached(root_str: str) -> ProjectLayout:
    root = Path(root_str)
    default = ProjectLayout()
    if not root.is_dir():
        return default

    source_roots: list[str] = []
    for container in _CONTAINER_DIRS:
        if (root / container).is_dir() and (container == "src" or _has_python(root / container)):
            source_roots = [container]
            break
    if not source_roots:
        try:
            entries = sorted(root.iterdir(), key=lambda p: p.name)
        except OSError:
            return default
        for entry in entries:
            name = entry.name
            if (
                name.startswith(".")
                or name in _SKIP_DIRS
                or name.endswith((".egg-info", ".dist-info"))
            ):
                continue
            is_package = (
                entry.is_dir()
                and name not in _NON_PRODUCT_DIRS
                and (entry / "__init__.py").is_file()
            )
            is_module = (
                entry.is_file()
                and entry.suffix == ".py"
                and name not in _NON_PRODUCT_FILES
                and not name.startswith("test_")
                and not name.endswith("_test.py")
            )
            if is_package or is_module:
                source_roots.append(name)
    if not source_roots:
        return default

    test_roots = [d for d in _TOP_TEST_DIRS if (root / d).is_dir()]
    inline = _has_inline_tests(root, source_roots)
    if not test_roots:
        # Inline-only projects (SymPy) still get a conventional place for new test modules.
        test_roots = [] if inline else ["tests"]
    return ProjectLayout(source_roots=source_roots, test_roots=test_roots, inline_tests=inline)


def clear_layout_cache() -> None:
    _detect_cached.cache_clear()
