"""Deterministic evidence and test-integrity checks, independent of agent reports."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import re
import subprocess
import tomllib
from pathlib import Path

from agentic_swe.tools.schemas import DEFAULT_SKIP_DIRS, is_test_infrastructure
from agentic_swe.tools.scrubber import win_subprocess_kwargs


def workspace_manifest(root: Path) -> dict[str, str]:
    """Hash source, tests and runner configuration; never follow links outside the repo."""
    files: list[Path] = []
    for name in ("src", "tests"):
        base = root / name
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
    )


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


def repair_long_test_assertions(root: Path, output: str, allowed_files: set[str]) -> list[str]:
    """Wrap simple E501 assertions only when the full Python AST is unchanged."""
    diagnostics = ruff_diagnostics(output)
    if not diagnostics or any(
        code != "E501" or path not in allowed_files for code, path, _ in diagnostics
    ):
        return []
    changes: dict[Path, bytes] = {}
    for rel in sorted({path for _, path, _ in diagnostics}):
        path = (root / rel).resolve()
        if (
            not path.is_relative_to(root)
            or not rel.startswith("tests/")
            or is_test_infrastructure(rel)
        ):
            return []
        try:
            original = path.read_bytes()
            source = original.decode("utf-8")
            before = ast.dump(ast.parse(source, type_comments=True), include_attributes=False)
            lines = source.splitlines(keepends=True)
            for line_no in sorted({n for _, p, n in diagnostics if p == rel}, reverse=True):
                if not 1 <= line_no <= len(lines):
                    return []
                line = lines[line_no - 1]
                match = re.fullmatch(r"([ \t]*)assert ([^\r\n#]+)(\r?\n)?", line)
                if not match:
                    return []
                indent, expression, newline = match.groups()
                eol = newline or "\n"
                lines[line_no - 1] = (
                    f"{indent}assert ({eol}{indent}    {expression}{eol}{indent}){newline or ''}"
                )
            updated = "".join(lines)
            if ast.dump(ast.parse(updated, type_comments=True), include_attributes=False) != before:
                return []
            changes[path] = updated.encode("utf-8")
        except (OSError, UnicodeError, SyntaxError, ValueError):
            return []
    for path, content in changes.items():
        path.write_bytes(content)
    return sorted({p for _, p, _ in diagnostics})


_SAFE_FORMAT_FIX_CODES = frozenset({"I001", "W291", "W292", "W293", "W391"})


def _scope_signature(source: str) -> dict[str, object] | None:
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
                        k.arg == "autouse" and not (
                            isinstance(k.value, ast.Constant) and k.value.value is False
                        )
                        for k in call.keywords
                    ):
                        autouse.add(prefix + node.name)
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(
                node.value.value, str
            ):
                continue  # Docstrings do not change behavior.
            else:
                statements.append(prefix + ast.dump(node, include_attributes=False))
                if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    bound.update(prefix + t.id for t in targets if isinstance(t, ast.Name))

    walk(tree.body, "")
    return {
        "functions": _test_functions(source),
        "imports": imports,
        "statements": statements,
        "autouse": autouse,
        "names": names,
        "bound": bound,
    }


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
    old_functions: dict[str, str] = old["functions"]  # type: ignore[assignment]
    new_functions: dict[str, str] = new["functions"]  # type: ignore[assignment]
    for name, body in old_functions.items():
        if new_functions.get(name) != body:
            issues.append(f"Locked test/fixture changed or removed: {name}")
    missing_imports = old["imports"] - new["imports"]  # type: ignore[operator]
    for module, name, asname, _level in sorted(missing_imports):
        issues.append(f"Locked import removed: {module + '.' if module else ''}{name}"
                      f"{' as ' + asname if asname else ''}")
    remaining = list(new["statements"])  # type: ignore[call-overload]
    for stmt in old["statements"]:  # type: ignore[attr-defined]
        if stmt in remaining:
            remaining.remove(stmt)
        else:
            issues.append(f"Locked module/class statement changed or removed: {stmt[:160]}")
    for name in sorted(new["autouse"] - old["autouse"]):  # type: ignore[operator]
        issues.append(f"New autouse fixture would affect locked tests: {name}")
    new_bindings = new["bound"] - old["bound"]  # type: ignore[operator]
    for name in sorted(new_bindings & old["names"]):  # type: ignore[operator]
        issues.append(f"Name used by locked tests is rebound: {name}")
    return issues


def _format_only_change(previous: str, current: str) -> bool:
    return (
        not locked_test_preservation_issues(previous, current)
        and not locked_test_preservation_issues(current, previous)
    )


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
        p not in allowed_files or not p.startswith("tests/") or is_test_infrastructure(p)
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
            [python_exe, "-m", "ruff", "check", "--fix", "--no-cache", "--exit-zero",
             "--select", ",".join(sorted(_SAFE_FORMAT_FIX_CODES)), *fix_paths],
            check=False, cwd=root, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=60, **win_subprocess_kwargs(),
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
        targets: list[ast.AST] = []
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

    diff = git("diff", "--name-only", "-z", baseline_sha, "--", "tests")
    untracked = git("ls-files", "-z", "--others", "--exclude-standard", "--", "tests")
    if diff.returncode or untracked.returncode:
        return ["Unable to verify test changes against the trusted Git baseline."]
    paths = (set(diff.stdout.split("\0")) | set(untracked.stdout.split("\0"))) - {""}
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
