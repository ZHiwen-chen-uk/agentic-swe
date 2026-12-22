"""Deterministic evidence and test-integrity checks, independent of agent reports."""

from __future__ import annotations

import ast
import copy
import hashlib
import io
import json
import os
import re
import subprocess
import tokenize
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from agentic_swe.core.state import ProjectState, TaskNode
from agentic_swe.tools.layout import ProjectLayout
from agentic_swe.tools.schemas import DEFAULT_SKIP_DIRS, is_test_infrastructure
from agentic_swe.tools.scrubber import win_subprocess_kwargs


def required_tests(node: TaskNode) -> list[str]:
    """The same files must provide execution evidence at every delivery entry point."""
    files = [*node.test_files, *node.locked_test_files, *node.supplemental_test_files]
    return sorted({Path(rel.replace("\\", "/")).as_posix() for rel in files})


def approved_verification_files(state: ProjectState, node: TaskNode, workspace: Path) -> set[str]:
    """Bind exceptions to an exact reviewed version. An edit grant alone is not evidence."""
    expected: dict[str, str] = {}
    for request in state.amendment_requests:
        if request.node_id != node.id or request.status != "approved" or not request.applied:
            continue
        for raw in request.target_test_files:
            digest = request.applied_file_digests.get(raw, "")
            expected[raw.replace("\\", "/")] = digest.removeprefix("sha256:")
    # An explicit manual handoff locks the versions the operator has just reviewed.
    expected.update(node.external_test_digests)
    approved: set[str] = set()
    for rel in required_tests(node):
        if rel not in expected or is_test_infrastructure(rel):
            continue
        try:
            path = (workspace / rel).resolve()
            if not path.is_relative_to(workspace) or not path.is_file():
                continue
            if hashlib.sha256(path.read_bytes()).hexdigest() == expected[rel]:
                approved.add(rel)
        except (OSError, RuntimeError):
            continue
    return approved


def workspace_manifest(root: Path) -> dict[str, str]:
    """Hash source, tests and runner configuration; never follow links outside the repo."""
    files: list[Path] = []
    for name in ProjectLayout.detect(root).scan_roots():
        base = root / name
        if base.is_file():
            files.append(base)
            continue
        if not base.is_dir():
            continue
        for directory, dirs, names in os.walk(base, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in DEFAULT_SKIP_DIRS)
            files.extend(Path(directory) / name for name in sorted(names))
    files.extend(p for p in root.iterdir() if p.is_file() and is_test_infrastructure(p.name))
    manifest: dict[str, str] = {}
    for path in sorted(files):
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Verification input escapes workspace: {path}")
        manifest[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return manifest


def manifest_digest(manifest: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def environment_failure(output: str, exit_code: int | None = None) -> bool:
    """Do not classify application TypeError/ImportError as runner configuration errors."""
    lowered = output.lower()
    return (
        "internalerror>" in lowered
        or "no module named pytest" in lowered
        or "no module named 'pytest'" in lowered
        or "no module named ruff" in lowered
        or "no module named mypy" in lowered
        or (exit_code == 4 and ("usage:" in lowered or "error:" in lowered))
        or "modulenotfounderror: no module named 'pytest_" in lowered
        # The pyright PyPI wrapper fetches Node.js on first use; that is setup, not code.
        or "nodeenv" in lowered
        or "npm err!" in lowered
        or "could not find a compatible version of node" in lowered
    )


_MISSING_COMMAND_RES = (
    re.compile(r"'([^'\s]+)' 不是内部或外部命令"),
    re.compile(r"'([^'\s]+)' is not recognized as an internal or external command", re.IGNORECASE),
    re.compile(r"(?:^|[\s:])([\w.-]+): (?:command )?not found\b", re.MULTILINE),
    re.compile(
        r"The term '([^'\s]+)' is not recognized as (?:the )?name of a cmdlet", re.IGNORECASE
    ),
    re.compile(r"No module named '?([\w.]+)'?"),
)


def missing_command(text: str) -> str | None:
    """Name of a tool a worker could not run because it is not installed, if any.

    Only meaningful once the deterministic gate has passed: then a missing tool is an
    environment gap, not a product defect (a product ImportError would fail the gate).
    """
    for pattern in _MISSING_COMMAND_RES:
        if match := pattern.search(text or ""):
            return match.group(1)
    return None


def ruff_diagnostics(output: str) -> list[tuple[str, str, int]]:
    """Read Ruff's default diagnostics; fail closed on incomplete or mixed output."""
    lines = output.splitlines()
    headers = [
        (i, m.group(1)) for i, line in enumerate(lines) if (m := re.match(r"^([A-Z]+\d+)\s", line))
    ]
    results: list[tuple[str, str, int]] = []
    for pos, (index, code) in enumerate(headers):
        end = headers[pos + 1][0] if pos + 1 < len(headers) else len(lines)
        locations = [
            re.match(r"\s*-->\s+(.+?):(\d+):(\d+)\s*$", line) for line in lines[index + 1 : end]
        ]
        found = [m for m in locations if m]
        if len(found) != 1:
            return []
        results.append((code, found[0].group(1).replace("\\", "/"), int(found[0].group(2))))
    count = re.search(r"^Found (\d+) errors?\.", output, re.MULTILINE)
    if not count or int(count.group(1)) != len(results):
        return []
    return results


_LINE_LIMIT_RE = re.compile(r"E501 Line too long \(\d+ > (\d+)\)")
_COMPARE_OPS: dict[type[ast.cmpop], str] = {
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Is: "is",
    ast.IsNot: "is not",
    ast.In: "in",
    ast.NotIn: "not in",
}


def _render_assert(stmt: ast.Assert, source: str, indent: str, limit: int) -> list[str] | None:
    """Lay out one assert within ``limit`` columns, or ``None`` if no simple layout fits."""
    test = ast.get_source_segment(source, stmt.test)
    msg = ast.get_source_segment(source, stmt.msg) if stmt.msg is not None else None
    if test is None or "\n" in test or (msg is not None and "\n" in msg):
        return None
    tail = f", {msg}" if msg is not None else ""
    inner = indent + "    "
    candidates = [[f"{indent}assert (", f"{inner}{test}", f"{indent}){tail}"]]
    node = stmt.test
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        left = ast.get_source_segment(source, node.left)
        right = ast.get_source_segment(source, node.comparators[0])
        op = _COMPARE_OPS.get(type(node.ops[0]))
        if left and right and op and "\n" not in left + right:
            candidates.append(
                [f"{indent}assert (", f"{inner}{left}", f"{inner}{op} {right}", f"{indent}){tail}"]
            )
    for lines in candidates:
        if all(len(line) <= limit for line in lines):
            return lines
    return None


def repair_long_test_assertions(root: Path, output: str, allowed_files: set[str]) -> list[str]:
    """Re-lay out over-long assert statements in tests; apply only if the AST is unchanged.

    Works on the whole enclosing ``assert`` statement, so an assertion that was already
    wrapped in parentheses but is still too long is split at its comparison operator.
    """
    diagnostics = ruff_diagnostics(output)
    if not diagnostics or any(
        code != "E501" or path not in allowed_files for code, path, _ in diagnostics
    ):
        return []
    limit_match = _LINE_LIMIT_RE.search(output)
    limit = int(limit_match.group(1)) if limit_match else 88
    changes: dict[Path, bytes] = {}
    for rel in sorted({path for _, path, _ in diagnostics}):
        path = (root / rel).resolve()
        if (
            not path.is_relative_to(root)
            or not ProjectLayout.detect(root).is_test(rel)
            or is_test_infrastructure(rel)
        ):
            return []
        try:
            original = path.read_bytes()
            source = original.decode("utf-8")
            tree = ast.parse(source, type_comments=True)
            before = ast.dump(tree, include_attributes=False)
            lines = source.splitlines(keepends=True)
            eol = "\r\n" if lines and lines[0].endswith("\r\n") else "\n"
            comment_rows = {
                tok.start[0]
                for tok in tokenize.generate_tokens(io.StringIO(source).readline)
                if tok.type == tokenize.COMMENT
            }
            asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            targets: dict[int, ast.Assert] = {}
            for line_no in {n for _, p, n in diagnostics if p == rel}:
                enclosing = [
                    a for a in asserts if a.lineno <= line_no <= (a.end_lineno or a.lineno)
                ]
                if not enclosing:
                    return []
                stmt = min(enclosing, key=lambda a: (a.end_lineno or a.lineno) - a.lineno)
                targets[stmt.lineno] = stmt
            for first in sorted(targets, reverse=True):
                stmt = targets[first]
                last = stmt.end_lineno or first
                head, tail = lines[first - 1], lines[last - 1]
                indent = head[: stmt.col_offset]
                end_col = stmt.end_col_offset or 0
                if (
                    indent.strip()
                    or tail[end_col:].strip()
                    or comment_rows & set(range(first, last + 1))
                ):
                    return []  # Shares its lines with other code or comments.
                rendered = _render_assert(stmt, source, indent, limit)
                if rendered is None:
                    return []
                lines[first - 1 : last] = [line + eol for line in rendered]
            updated = "".join(lines)
            if ast.dump(ast.parse(updated, type_comments=True), include_attributes=False) != before:
                return []
            changes[path] = updated.encode("utf-8")
        except (OSError, UnicodeError, SyntaxError, ValueError, tokenize.TokenError):
            return []
    for path, content in changes.items():
        path.write_bytes(content)
    return sorted({p for _, p, _ in diagnostics})


class _CheckLike(Protocol):
    name: str
    passed: bool
    output: str
    error: str | None
    log_path: str | None


_PYTEST_LOCATION_RE = re.compile(r"^(\S+\.py):(\d+): (\w+(?:Error|Exception|Exit)?\w*)$")
_PYTEST_SUMMARY_RE = re.compile(r"^=*\s*(\d+ (?:failed|passed|error|errors)\b.*?)\s*=*$")
_MYPY_LOCATION_RE = re.compile(r"^\S+\.pyi?:\d+: (?:error|note):")
_RUFF_HEADER_RE = re.compile(r"^([A-Z]{1,4}\d{3,4}) (?:\[\*\] )?(.+)$")
_RUFF_LOCATION_RE = re.compile(r"^\s*-->\s+(.+?):(\d+):(\d+)\s*$")


def _clip(lines: list[str], budget: int) -> str:
    out: list[str] = []
    used = 0
    for line in lines:
        if used + len(line) + 1 > budget:
            out.append(f"... ({len(lines) - len(out)} more lines in the full log)")
            break
        out.append(line)
        used += len(line) + 1
    return "\n".join(out)


def _pytest_digest(output: str) -> list[str]:
    """Distinct exception lines (with counts), where they were raised, and failing test ids."""
    lines = output.splitlines()
    errors: dict[str, int] = {}
    locations: dict[str, int] = {}
    failed: list[str] = []
    summary = ""
    for line in lines:
        stripped = line.strip()
        if line.startswith("E ") and stripped[1:].strip():
            message = stripped[1:].strip()
            errors[message] = errors.get(message, 0) + 1
        elif _PYTEST_LOCATION_RE.match(stripped):
            locations[stripped] = locations.get(stripped, 0) + 1
        elif stripped.startswith(("FAILED ", "ERROR ")):
            failed.append(stripped.split(" - ", 1)[0])
        elif (m := _PYTEST_SUMMARY_RE.match(stripped)) and (
            "failed" in stripped or "error" in stripped
        ):
            summary = m.group(1)
    out: list[str] = []
    if summary:
        out.append(f"Result: {summary}")
    if errors:
        out.append("Distinct errors (count x message):")
        out.extend(f"  {n} x {msg}" for msg, n in sorted(errors.items(), key=lambda kv: -kv[1]))
    if locations:
        out.append("Raised at:")
        out.extend(
            f"  {loc}" + (f"  (x{n})" if n > 1 else "")
            for loc, n in sorted(locations.items(), key=lambda kv: -kv[1])
        )
    if failed:
        out.append(f"Failing tests ({len(failed)}):")
        out.extend(f"  {t}" for t in failed)
    return out


def _mypy_digest(output: str) -> list[str]:
    """Type errors with wrapped continuation lines joined; source excerpts dropped."""
    entries: list[str] = []
    for line in output.splitlines():
        if _MYPY_LOCATION_RE.match(line):
            entries.append(line.strip())
        elif (
            entries
            and line
            and not line[0].isspace()
            and not line.startswith(("Found ", "Success"))
        ):
            entries[-1] += " " + line.strip()  # mypy wraps long messages onto the next line
        elif line.startswith("Found "):
            entries.append(line.strip())
    errors = [e for e in entries if ": error:" in e or e.startswith("Found ")]
    notes = [e for e in entries if ": note:" in e]
    return errors + notes[:12]


_PYRIGHT_DIAG_RE = re.compile(r"^\s*(\S.*?):(\d+):(\d+) - (error|warning): (.*)$")


def _pyright_digest(output: str) -> list[str]:
    """`path:line:col - error: message (rule)` lines (errors first) plus the summary."""
    errors: list[str] = []
    warnings: list[str] = []
    summary = ""
    for line in output.splitlines():
        if m := _PYRIGHT_DIAG_RE.match(line):
            entry = f"{m.group(1)}:{m.group(2)} {m.group(4)}: {m.group(5).strip()}"
            (errors if m.group(4) == "error" else warnings).append(entry)
        elif re.match(r"^\d+ errors?, \d+ warnings?", line.strip()):
            summary = line.strip()
    return errors + warnings[:5] + ([summary] if summary else [])


def _looks_like_test_path(path: str) -> bool:
    """Layout-free test-file convention (the digest has no workspace to detect a layout)."""
    parts = path.replace("\\", "/").split("/")
    name = parts[-1]
    return (
        parts[0] in ("tests", "testing")
        or "tests" in parts[:-1]
        or name.startswith("test_")
        or name.endswith("_test.py")
    )


def _ruff_digest(output: str) -> tuple[list[str], list[str]]:
    """Split Ruff findings into (source, tests) as `path:line CODE message` lines."""
    src: list[str] = []
    tests: list[str] = []
    pending: tuple[str, str] | None = None
    for line in output.splitlines():
        if m := _RUFF_HEADER_RE.match(line):
            pending = (m.group(1), m.group(2))
        elif pending and (loc := _RUFF_LOCATION_RE.match(line)):
            path = loc.group(1).replace("\\", "/")
            entry = f"{path}:{loc.group(2)} {pending[0]} {pending[1]}"
            (tests if _looks_like_test_path(path) else src).append(entry)
            pending = None
    return src, tests


def failure_digest(checks: Sequence[_CheckLike], *, budget: int = 3600) -> str:
    """Role-useful summary of failed gate checks that always fits the feedback budget.

    The raw combined output used to be cut at a fixed length, which on large pytest or
    mypy output dropped the one line the next worker needed (e.g. the actual TypeError).
    Each failed check now gets its own share, behavior failures first, test-file lint last
    (it belongs to the Tester, never the Coder). Full logs stay available by path.
    """
    failed = [c for c in checks if not c.passed]
    if not failed:
        return ""
    order = {
        "regression_tests": 0,
        "independent_acceptance": 1,
        "typecheck": 2,
        "pyright": 2,
        "linter": 3,
    }
    failed.sort(key=lambda c: order.get(c.name, -1))
    sections: list[tuple[str, list[str], str | None]] = []
    test_lint: list[str] = []
    for check in failed:
        output = check.output or ""
        if check.name in {"regression_tests", "independent_acceptance"}:
            body = _pytest_digest(output)
        elif check.name == "typecheck":
            body = _mypy_digest(output)
        elif check.name == "pyright":
            body = _pyright_digest(output)
        elif check.name == "linter":
            body, test_lint = _ruff_digest(output)
            if not body and not test_lint:
                body = output.splitlines()
        else:
            body = output.splitlines()
        if not body and check.name == "linter":
            continue
        if not body:
            body = (check.error or "FAILED").splitlines() + output.splitlines()
        sections.append((f"[{check.name}] {check.error or 'FAILED'}", body, check.log_path))
    if test_lint:
        sections.append(
            (
                "[linter:tests] Test-file style issues (Tester fixes these; Coder must not edit tests/)",
                test_lint,
                None,
            )
        )
    share = max(400, budget // max(1, len(sections)))
    parts = []
    for header, body, log_path in sections:
        text = header + "\n" + _clip(body, share - len(header) - 80)
        if log_path:
            text += f"\n(full log: {log_path})"
        parts.append(text)
    return "\n\n".join(parts)[:budget]


_SAFE_FORMAT_FIX_CODES = frozenset({"I001", "W291", "W292", "W293", "W391"})


@dataclass
class _ScopeSignature:
    functions: dict[str, str]
    imports: set[tuple[str, str, str, int]] = field(default_factory=set)
    statements: list[str] = field(default_factory=list)
    autouse: set[str] = field(default_factory=set)
    names: set[str] = field(default_factory=set)
    bound: set[str] = field(default_factory=set)


def _scope_signature(source: str) -> _ScopeSignature | None:
    """Everything a test file's behavior depends on, ignoring layout and import ordering."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    imports: set[tuple[str, str, str, int]] = set()
    statements: list[str] = []
    autouse: set[str] = set()
    names: set[str] = set()
    bound: set[str] = set()

    def walk(body: list[ast.stmt], prefix: str) -> None:
        for node in body:
            if isinstance(node, ast.Import):
                imports.update(("", a.name, a.asname or "", 0) for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.update(
                    (node.module or "", a.name, a.asname or "", node.level) for a in node.names
                )
            elif isinstance(node, ast.ClassDef):
                names.add(prefix + node.name)
                header = copy.copy(node)
                header.body = []
                statements.append(prefix + ast.dump(header, include_attributes=False))
                walk(node.body, prefix + node.name + ".")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names.add(prefix + node.name)
                for deco in node.decorator_list:
                    call = deco if isinstance(deco, ast.Call) else None
                    if call and any(
                        k.arg == "autouse"
                        and not (isinstance(k.value, ast.Constant) and k.value.value is False)
                        for k in call.keywords
                    ):
                        autouse.add(prefix + node.name)
            elif (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                continue  # Docstrings do not change behavior.
            else:
                statements.append(prefix + ast.dump(node, include_attributes=False))
                if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    bound.update(prefix + t.id for t in targets if isinstance(t, ast.Name))

    walk(tree.body, "")
    return _ScopeSignature(_test_functions(source), imports, statements, autouse, names, bound)


def locked_test_preservation_issues(previous: str, current: str) -> list[str]:
    """Allow appending tests and reformatting a locked file; never weakening what it holds.

    Every test/fixture body, class header and module/class-level statement of the locked
    version must survive unchanged (layout, comments and import order are free). New code
    may not add autouse fixtures or rebind names the locked tests rely on.
    """
    if previous == current:
        return []
    old, new = _scope_signature(previous), _scope_signature(current)
    if old is None:
        return []  # Nothing verifiable was locked; the syntax gate reports the file.
    if new is None:
        return ["Locked test file no longer parses; it was restored to the locked version."]
    issues: list[str] = []
    for name, body in old.functions.items():
        if new.functions.get(name) != body:
            issues.append(f"Locked test/fixture changed or removed: {name}")
    for module, name, asname, _level in sorted(old.imports - new.imports):
        issues.append(
            f"Locked import removed: {module + '.' if module else ''}{name}"
            f"{' as ' + asname if asname else ''}"
        )
    remaining = list(new.statements)
    for stmt in old.statements:
        if stmt in remaining:
            remaining.remove(stmt)
        else:
            issues.append(f"Locked module/class statement changed or removed: {stmt[:160]}")
    for name in sorted(new.autouse - old.autouse):
        issues.append(f"New autouse fixture would affect locked tests: {name}")
    for name in sorted((new.bound - old.bound) & old.names):
        issues.append(f"Name used by locked tests is rebound: {name}")
    return issues


def _format_only_change(previous: str, current: str) -> bool:
    return not locked_test_preservation_issues(
        previous, current
    ) and not locked_test_preservation_issues(current, previous)


def repair_test_formatting(
    root: Path, python_exe: str, output: str, allowed_files: set[str]
) -> list[str]:
    """Deterministically fix layout-only Ruff findings in node test files, without an LLM.

    Applies only when every diagnostic is a layout rule in an allowed (node-owned) test file.
    Ruff's own fixer handles whitespace and import sorting; results are accepted only if the
    test semantics are provably unchanged, otherwise every file is restored.
    """
    diagnostics = ruff_diagnostics(output)
    if not diagnostics:
        return []
    codes = {code for code, _, _ in diagnostics}
    paths = sorted({path for _, path, _ in diagnostics})
    if not codes <= (_SAFE_FORMAT_FIX_CODES | {"E501"}) or any(
        p not in allowed_files
        or not ProjectLayout.detect(root).is_test(p)
        or is_test_infrastructure(p)
        or not (root / p).resolve().is_relative_to(root)
        for p in paths
    ):
        return []
    if not codes & _SAFE_FORMAT_FIX_CODES:
        return repair_long_test_assertions(root, output, allowed_files)
    fix_paths = sorted({p for code, p, _ in diagnostics if code in _SAFE_FORMAT_FIX_CODES})
    try:
        originals = {p: (root / p).read_bytes() for p in fix_paths}
    except OSError:
        return []
    try:
        result = subprocess.run(
            [
                python_exe,
                "-m",
                "ruff",
                "check",
                "--fix",
                "--no-cache",
                "--exit-zero",
                "--select",
                ",".join(sorted(_SAFE_FORMAT_FIX_CODES)),
                *fix_paths,
            ],
            check=False,
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            **win_subprocess_kwargs(),
        )
        ok = result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        ok = False
    changed: list[str] = []
    for rel, before in originals.items():
        path = root / rel
        try:
            after = path.read_bytes()
            if after == before:
                continue
            if not ok or not _format_only_change(before.decode("utf-8"), after.decode("utf-8")):
                raise ValueError("unsafe format change")
            changed.append(rel)
        except (OSError, UnicodeError, ValueError):
            for restore_rel, content in originals.items():
                try:
                    (root / restore_rel).write_bytes(content)
                except OSError:
                    pass
            return []
    return changed


def _production_mutations(source: str, roots: set[str]) -> set[str]:
    """Flag persistent mutation of imported product objects (scoped mocks remain reviewable).

    This is a conservative static guard, not a Python sandbox. Final diff review and
    independently supplied acceptance tests are separate defenses.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()  # The syntax gate reports this with line information.
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(
                a.asname or a.name.split(".")[0]
                for a in node.names
                if a.name.split(".")[0] in roots
            )
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in roots:
            imported.update(a.asname or a.name for a in node.names)

    def imported_object(node: ast.AST) -> bool:
        while isinstance(node, (ast.Attribute, ast.Subscript)):
            node = node.value
        return isinstance(node, ast.Name) and node.id in imported

    mutations: set[str] = set()
    for node in ast.walk(tree):
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        elif isinstance(node, ast.Delete):
            targets = node.targets
        if any(
            isinstance(t, (ast.Attribute, ast.Subscript)) and imported_object(t) for t in targets
        ):
            mutations.add(ast.unparse(node))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"setattr", "delattr"}
            and node.args
            and imported_object(node.args[0])
        ):
            mutations.add(ast.unparse(node))
    return mutations


def _test_functions(source: str) -> dict[str, str]:
    """Existing assertions/fixtures are trusted; adding tests is allowed, weakening is reviewed."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    result: dict[str, str] = {}

    def walk(body: list[ast.stmt], prefix: str = "") -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                walk(node.body, prefix + node.name + ".")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                result[prefix + node.name] = ast.dump(node, include_attributes=False)

    walk(tree.body)
    return result


_NON_PRODUCT_TOP_DIRS = frozenset(
    {"tests", "test", "docs", "doc", "scripts", "examples", "benchmarks", "wiki"}
)
_NON_PRODUCT_TOP_FILES = frozenset({"setup.py", "conftest.py", "noxfile.py", "fabfile.py"})


def _discover_product_roots(root: Path) -> set[str]:
    """Identify importable product package/module roots for both `src/` and flat repo layouts."""
    roots: set[str] = set()
    src = root / "src"
    if src.is_dir():
        for entry in src.iterdir():
            if (
                entry.name in DEFAULT_SKIP_DIRS
                or entry.name.startswith(".")
                or entry.name.endswith((".egg-info", ".dist-info"))
            ):
                continue
            roots.add(entry.stem if entry.is_file() else entry.name)

    for entry in root.iterdir():
        if (
            entry.name in DEFAULT_SKIP_DIRS
            or entry.name in _NON_PRODUCT_TOP_DIRS
            or entry.name.startswith(".")
            or entry.name.endswith((".egg-info", ".dist-info"))
        ):
            continue
        if entry.is_dir() and (entry / "__init__.py").is_file():
            roots.add(entry.name)
        elif (
            entry.is_file()
            and entry.suffix == ".py"
            and entry.name not in _NON_PRODUCT_TOP_FILES
            and not entry.name.startswith("test_")
            and not entry.name.endswith("_test.py")
        ):
            roots.add(entry.stem)

    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        try:
            proj_name = (
                tomllib.loads(pyproject.read_text(encoding="utf-8"))
                .get("project", {})
                .get("name", "")
            )
            if isinstance(proj_name, str) and proj_name.strip():
                roots.add(proj_name.strip().replace("-", "_"))
        except (OSError, tomllib.TOMLDecodeError):
            pass
    return roots


def review_test_changes(
    root: Path, baseline_sha: str | None, approved_test_files: set[str] | None = None
) -> list[str]:
    """Reject changed runner infrastructure and new persistent product monkeypatches."""
    if baseline_sha is None:
        return []

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            check=False,
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            **win_subprocess_kwargs(),
        )

    layout = ProjectLayout.detect(root)
    scope = [*layout.test_roots, *(layout.source_roots if layout.inline_tests else [])]
    if not scope:
        return []
    diff = git("diff", "--name-only", "-z", baseline_sha, "--", *scope)
    untracked = git("ls-files", "-z", "--others", "--exclude-standard", "--", *scope)
    if diff.returncode or untracked.returncode:
        return ["Unable to verify test changes against the trusted Git baseline."]
    paths = {
        p
        for p in (set(diff.stdout.split("\0")) | set(untracked.stdout.split("\0")))
        if p and layout.is_test(p)
    }
    roots = _discover_product_roots(root)
    issues: list[str] = []
    for rel in sorted(paths):
        path = (root / rel).resolve()
        if not path.is_relative_to(root):
            issues.append(f"Test path escapes workspace: {rel}")
            continue
        if is_test_infrastructure(rel):
            issues.append(f"Protected test infrastructure changed: {rel}")
            continue
        if path.suffix != ".py":
            continue
        old = git("show", f"{baseline_sha}:{rel}")
        previous = old.stdout if old.returncode == 0 else ""
        current = path.read_text(encoding="utf-8") if path.is_file() else ""
        if rel not in (approved_test_files or set()):
            old_functions, new_functions = _test_functions(previous), _test_functions(current)
            for name, body in old_functions.items():
                if new_functions.get(name) != body:
                    issues.append(
                        f"Existing test/fixture changed without amendment approval: {rel}::{name}"
                    )
        old_mutations = _production_mutations(previous, roots)
        new_mutations = _production_mutations(current, roots)
        for mutation in sorted(new_mutations - old_mutations):
            issues.append(f"Persistent production-object mutation in {rel}: {mutation[:240]}")
    return issues
