"""Which development tools a target project declares, and which of them are missing.

SWE may install a tool on its own only when the *project* declares it (pyproject extras,
PEP 735 dependency groups, or a dev/test requirements file). What to install is decided by
the repository, never by model output; anything else needs the user's approval.
"""

from __future__ import annotations

import re
import subprocess
import tomllib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from agentic_swe.tools.scrubber import build_safe_shell_env, win_subprocess_kwargs

_REQUIREMENT_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_PACKAGE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
_REQUIREMENTS_FILES = (
    "requirements-dev.txt",
    "dev-requirements.txt",
    "requirements_dev.txt",
    "requirements-test.txt",
    "test-requirements.txt",
    "requirements/dev.txt",
    "requirements/test.txt",
    "requirements/tests.txt",
)
# Commands / import names whose package is named differently.
_COMMAND_PACKAGES = {
    "py.test": "pytest",
    "yaml": "PyYAML",
    "cv2": "opencv-python",
    "PIL": "Pillow",
    "sklearn": "scikit-learn",
    "bs4": "beautifulsoup4",
    "dateutil": "python-dateutil",
    "dotenv": "python-dotenv",
    "jwt": "PyJWT",
    "attr": "attrs",
}
# Tools the integration gate itself may run when the project declares them.
GATE_TOOLS = ("pytest", "ruff", "mypy", "pyright")


def normalize_name(name: str) -> str:
    """PEP 503 normalization (``Foo_Bar`` and ``foo-bar`` are the same project)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def is_safe_package_name(name: str) -> bool:
    """A bare project name: no versions, URLs, paths or pip options."""
    return bool(_PACKAGE_NAME_RE.fullmatch(name or ""))


def _add(found: dict[str, str], requirement: Any) -> None:
    if not isinstance(requirement, str):
        return
    requirement = requirement.split("#", 1)[0].strip()
    if not requirement or requirement.startswith("-"):
        return
    if match := _REQUIREMENT_NAME_RE.match(requirement):
        found.setdefault(normalize_name(match.group(1)), requirement)


def declared_dev_requirements(root: Path) -> dict[str, str]:
    """Normalized project name -> requirement string, from the project's own declarations."""
    found: dict[str, str] = {}
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            data = {}
        for requirements in (data.get("project", {}).get("optional-dependencies") or {}).values():
            for requirement in requirements or []:
                _add(found, requirement)
        groups = data.get("dependency-groups") or {}
        for requirements in groups.values():  # include-group tables are skipped, not followed
            for requirement in requirements or []:
                _add(found, requirement)
    for rel in _REQUIREMENTS_FILES:
        path = root / rel
        if not path.is_file():
            continue
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                _add(found, line)
        except (OSError, UnicodeError):
            continue
    return found


def package_for(tool: str) -> str:
    """Distribution name for a command or import name (``yaml`` -> ``PyYAML``)."""
    top = tool.split(".", 1)[0]
    return _COMMAND_PACKAGES.get(tool, _COMMAND_PACKAGES.get(top, top))


def declared_runtime_requirements(root: Path) -> dict[str, str]:
    """``[project].dependencies`` of the target, normalized name -> requirement."""
    found: dict[str, str] = {}
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            return found
        for requirement in data.get("project", {}).get("dependencies") or []:
            _add(found, requirement)
    return found


def declared_requirement_for(tool: str, declared: dict[str, str]) -> str | None:
    """The project's own requirement for a command/module name, if it declares one."""
    return declared.get(normalize_name(package_for(tool)))


def add_runtime_dependency(root: Path, requirement: str) -> bool:
    """Append ``requirement`` to ``[project].dependencies`` in place; True only if verified.

    A minimal text edit (comments and layout elsewhere stay untouched). Anything it cannot
    place unambiguously is left alone, and the result is re-parsed before it is kept.
    """
    path = root / "pyproject.toml"
    match = _REQUIREMENT_NAME_RE.match(requirement)
    if not path.is_file() or not match or not is_safe_package_name(match.group(1)):
        return False
    name = normalize_name(match.group(1))
    if name in declared_runtime_requirements(root):
        return True
    try:
        original = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return False
    lines = original.splitlines(keepends=True)
    eol = "\r\n" if lines and lines[0].endswith("\r\n") else "\n"
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == "[project]")
    except StopIteration:
        return False
    updated: str | None = None
    for i in range(start + 1, len(lines)):
        stripped = lines[i].strip()
        if stripped.startswith("["):
            break  # next table: [project] has no dependencies array to extend
        if re.match(r"dependencies\s*=\s*\[\s*\]\s*$", stripped):
            lines[i] = f'dependencies = [{eol}    "{requirement}",{eol}]{eol}'
            updated = "".join(lines)
            break
        if re.match(r"dependencies\s*=\s*\[\s*$", stripped):
            close = next(
                (j for j in range(i + 1, len(lines)) if lines[j].strip().startswith("]")), None
            )
            if close is None:
                return False
            lines.insert(close, f'    "{requirement}",{eol}')
            updated = "".join(lines)
            break
    if updated is None:
        return False
    try:
        path.write_text(updated, encoding="utf-8", newline="")
        if name in declared_runtime_requirements(root):
            return True
    except OSError:
        pass
    path.write_text(original, encoding="utf-8", newline="")
    return False


def tools_mentioned(texts: Iterable[str], declared: dict[str, str]) -> set[str]:
    """Declared project names that the plan or acceptance criteria refer to by name."""
    words = {normalize_name(w) for text in texts for w in re.findall(r"[A-Za-z][\w.-]+", text)}
    return {name for name in declared if name in words}


def missing_distributions(python_exe: str, names: Iterable[str], *, cwd: Path) -> list[str]:
    """Which of ``names`` are not installed in the target interpreter (fails closed: none)."""
    wanted = sorted({normalize_name(n) for n in names if is_safe_package_name(n)})
    if not wanted:
        return []
    script = (
        "import sys, importlib.metadata as m\n"
        "for n in sys.argv[1:]:\n"
        "    try:\n        m.distribution(n)\n"
        "    except m.PackageNotFoundError:\n        print(n)\n"
    )
    try:
        proc = subprocess.run(
            [python_exe, "-c", script, *wanted],
            cwd=str(cwd),
            env=build_safe_shell_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
            **win_subprocess_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip() in wanted]
