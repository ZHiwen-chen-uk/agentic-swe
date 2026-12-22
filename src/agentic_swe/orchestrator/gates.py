"""Deterministic Integration Verification Gate executed before every Git checkpoint.

Verifies code integrity independent of Tester LLM claims:
1. Python AST syntax check across src/ and tests/.
2. Optional deterministic linter (e.g., ruff check).
3. Optional deterministic typechecker (e.g., mypy).
4. Real regression test execution via hardened LocalExecutor.run_shell.
"""

from __future__ import annotations

import ast
import hashlib
import os
import re
import subprocess
import tempfile
import tomllib
import uuid
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from agentic_swe.orchestrator.verification import (
    environment_failure,
    manifest_digest,
    review_test_changes,
    ruff_diagnostics,
    workspace_manifest,
)
from agentic_swe.tools.dev_dependencies import declared_dev_requirements
from agentic_swe.tools.layout import ProjectLayout

# Verification tools an acceptance criterion may name. The gate can provide evidence only
# for those it actually runs in a given workspace (see IntegrationGate.verification_tools).
KNOWN_VERIFICATION_TOOLS = (
    "pytest",
    "mypy",
    "pyright",
    "ruff",
    "pylint",
    "flake8",
    "black",
    "isort",
    "bandit",
    "pyre",
    "pytype",
    "coverage",
    "tox",
    "nox",
    "pre-commit",
)


def mentions_tool(text: str, tool: str) -> bool:
    """Whole-word tool mention (``mypy`` in "mypy --strict", not in "mypyc_ext")."""
    return re.search(rf"(?<![\w-]){re.escape(tool)}(?![\w-])", text, re.IGNORECASE) is not None


from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.schemas import ExecutorPolicy
from agentic_swe.tools.scrubber import resolve_console_python, win_subprocess_kwargs

_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".agent_logs",
    ".agent_swe",
}

_PASSED_RE = re.compile(r"\b(\d+)\s+passed\b")
_FAILED_RE = re.compile(r"\b(\d+)\s+(?:failed|error|errors)\b")


class GateCheckResult(BaseModel):
    """Outcome of a single deterministic check inside IntegrationGate."""

    name: str
    passed: bool
    output: str = ""
    error: str | None = None
    exit_code: int | None = None
    log_path: str | None = None
    command: str | None = None
    report_path: str | None = None


class IntegrationGateConfig(BaseModel):
    """Configuration for deterministic post-node verification checks."""

    check_python_ast: bool = True
    linter_command: str | None = None
    typecheck_command: str | None = None
    pyright_command: str | None = None
    test_command: str | None = None
    require_tests: bool = True
    required_test_files: list[str] = Field(default_factory=list)
    timeout_sec: float = Field(default=180.0, gt=0.0)
    preflight_environment: bool = True
    use_project_checks: bool = True
    acceptance_test_dir: str | None = None
    required_acceptance_files: list[str] = Field(default_factory=list)


class IntegrationGateReport(BaseModel):
    """Aggregate report from IntegrationGate.verify()."""

    passed: bool
    checks: list[GateCheckResult] = Field(default_factory=list)
    passed_test_count: int | None = None
    failed_test_count: int | None = None
    verified_test_files: list[str] = Field(default_factory=list)
    missing_test_files: list[str] = Field(default_factory=list)
    combined_failure_output: str = ""
    evidence_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    git_commit_sha: str | None = None
    input_digest: str = ""
    output_digest: str = ""
    failure_origin: Literal["unknown", "implementation", "test", "environment"] = "unknown"
    acceptance_digest: str | None = None


class IntegrationGate:
    """Runs deterministic static & regression checks before checkpoint commit."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        config: IntegrationGateConfig | None = None,
        log_dir: str | Path | None = None,
        venv_path: str | Path | None = None,
        baseline_sha: str | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        # Node and merge gates share a pipeline configuration, never their file lists.
        self.config = config.model_copy(deep=True) if config else IntegrationGateConfig()
        self.log_dir = Path(log_dir).resolve() if log_dir is not None else None
        self.venv_path = Path(venv_path).resolve() if venv_path is not None else None
        self.baseline_sha = baseline_sha
        self.approved_test_files: set[str] = set()
        self.layout = ProjectLayout.detect(self.workspace_root)

    def _collect_python_files(self, roots: list[str] | None = None) -> list[Path]:
        target_roots = roots or self.layout.scan_roots()
        py_files: list[Path] = []
        for rel in target_roots:
            base = (self.workspace_root / rel).resolve()
            if not base.is_relative_to(self.workspace_root) or not base.exists():
                continue
            if base.is_file() and base.suffix == ".py":
                py_files.append(base)
                continue
            for root_dir, dirs, filenames in os.walk(base):
                dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
                for fname in sorted(filenames):
                    if fname.endswith(".py"):
                        py_files.append(Path(root_dir) / fname)
        return py_files

    def _check_python_ast(self, files: list[Path]) -> GateCheckResult:
        syntax_errors: list[str] = []
        for fpath in files:
            rel = fpath.relative_to(self.workspace_root).as_posix()
            try:
                source = fpath.read_text(encoding="utf-8", errors="replace")
                ast.parse(source, filename=rel)
            except SyntaxError as exc:
                syntax_errors.append(f"SyntaxError in {rel}, line {exc.lineno or 0}: {exc.msg}")
            except OSError as exc:
                syntax_errors.append(f"OSError reading {rel}: {exc}")

        if syntax_errors:
            return GateCheckResult(
                name="python_ast",
                passed=False,
                output="\n".join(syntax_errors),
                error=f"AST syntax check failed on {len(syntax_errors)} file(s).",
            )
        return GateCheckResult(
            name="python_ast",
            passed=True,
            output=f"AST syntax check passed ({len(files)} Python file(s)).",
        )

    def _count_test_files(self) -> int:
        roots = list(self.layout.test_roots)
        if self.layout.inline_tests:
            roots.extend(self.layout.source_roots)
        count = 0
        for rel_root in dict.fromkeys(roots):
            base = self.workspace_root / rel_root
            if not base.is_dir():
                continue
            for directory, dirs, filenames in os.walk(base):
                dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
                for fname in filenames:
                    if not fname.endswith(".py") or not (
                        fname.startswith("test_") or fname.endswith("_test.py")
                    ):
                        continue
                    rel = (Path(directory) / fname).relative_to(self.workspace_root).as_posix()
                    if self.layout.is_test(rel):
                        count += 1
        return count

    def _has_test_files(self) -> bool:
        return self._count_test_files() > 0

    def _effective_venv_path(self) -> Path | None:
        if self.venv_path is not None and self.venv_path.is_dir():
            return self.venv_path
        for cand_name in (".venv", "venv"):
            cand = self.workspace_root / cand_name
            if cand.is_dir():
                return cand.resolve()
        return None

    def _resolve_target_python(self) -> str:
        """Prefer the target workspace's own venv python so target dependencies & plugins match."""
        vpath = self._effective_venv_path()
        if vpath is not None:
            bin_dir = vpath / ("Scripts" if os.name == "nt" else "bin")
            for exe_name in ("python.exe", "python", "python3"):
                cand = bin_dir / exe_name
                if cand.is_file():
                    return str(cand)
        return resolve_console_python()

    def _target_has_module(self, python_exe: str, module_name: str) -> bool:
        """Check whether an optional tool module (e.g. ruff, mypy) is installed in target python."""
        vpath = self._effective_venv_path()
        if vpath is not None:
            bin_dir = vpath / ("Scripts" if os.name == "nt" else "bin")
            cli_name = f"{module_name}.exe" if os.name == "nt" else module_name
            if (bin_dir / cli_name).is_file():
                return True
        proc = subprocess.run(
            [
                python_exe,
                "-c",
                f"import importlib.util, sys; sys.exit(0 if importlib.util.find_spec({module_name!r}) else 1)",
            ],
            check=False,
            cwd=self.workspace_root,
            capture_output=True,
            text=True,
            timeout=15,
            **win_subprocess_kwargs(),
        )
        return proc.returncode == 0

    def _make_shell_executor(self) -> LocalExecutor:
        py_paths = [str(self.workspace_root)]
        src_dir = self.workspace_root / "src"
        if src_dir.is_dir():
            py_paths.insert(0, str(src_dir))
        extra_env = {"PYTHONPATH": os.pathsep.join(py_paths)}

        # Gate executor is read-only for write tools, shell-enabled for test/lint commands
        policy = ExecutorPolicy(
            role="tester",
            write_allowlist=[],
            allow_shell=True,
            shell_timeout_sec=self.config.timeout_sec,
        )
        return LocalExecutor(
            self.workspace_root,
            policy=policy,
            log_dir=self.log_dir,
            venv_path=self._effective_venv_path(),
            extra_env=extra_env,
        )

    @staticmethod
    def _parse_pytest_counts(output: str) -> tuple[int | None, int | None]:
        # Only the terminal summary: tracebacks can contain previous summaries or assertions.
        summary = next(
            (
                line
                for line in reversed(output.splitlines())
                if re.search(r"\b(?:passed|failed|errors?|skipped)\b.*\bin \d", line)
            ),
            "",
        )
        passed_matches = _PASSED_RE.findall(summary)
        failed_matches = _FAILED_RE.findall(summary)
        passed_cnt = sum(int(m) for m in passed_matches) if passed_matches else None
        failed_cnt = sum(int(m) for m in failed_matches) if failed_matches else None
        return passed_cnt, failed_cnt

    def preflight(self) -> GateCheckResult:
        """Exercise pytest configuration before paying for another coding round.

        Existing product/collection failures are allowed: fixing them may be the goal.
        Runner INTERNALERROR/usage failures are environment failures, not replanning signals.
        """
        if not self.config.preflight_environment or not self._has_test_files():
            return GateCheckResult(
                name="environment", passed=True, output="No baseline tests to collect."
            )
        command = f'"{self._resolve_target_python()}" -m pytest --collect-only -q'
        result = self._make_shell_executor().run_shell(command, timeout_sec=self.config.timeout_sec)
        failed = environment_failure(result.output, result.exit_code) or result.exit_code is None
        return GateCheckResult(
            name="environment",
            passed=not failed,
            command=command,
            output=result.output,
            error=result.error if failed else None,
            exit_code=result.exit_code,
            log_path=result.log_path,
        )

    def _independent_acceptance(self) -> tuple[GateCheckResult, str]:
        """Run an operator-supplied suite outside the agents' writable workspace."""
        root = Path(self.config.acceptance_test_dir or "").resolve()
        if not root.is_dir() or root.is_relative_to(self.workspace_root):
            return GateCheckResult(
                name="independent_acceptance",
                passed=False,
                error="acceptance_test_dir must be an existing directory outside the target workspace.",
            ), ""

        def digest() -> str:
            files = {}
            for directory, dirs, names in os.walk(root, followlinks=False):
                dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
                for name in sorted(names):
                    path = Path(directory) / name
                    if not path.resolve().is_relative_to(root):
                        raise ValueError("Acceptance input escapes the trusted directory.")
                    # Include support data, not just test code.
                    files[path.relative_to(root).as_posix()] = hashlib.sha256(
                        path.read_bytes()
                    ).hexdigest()
            return manifest_digest(files)

        before = digest()
        log_dir = self.log_dir or self.workspace_root / ".agent_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        # The target project's conftest/config must never configure the independent suite.
        with tempfile.TemporaryDirectory(prefix="acceptance_", dir=log_dir) as temp_dir:
            config_path = Path(temp_dir) / "pytest.ini"
            config_path.write_text("[pytest]\n", encoding="utf-8")
            junit_path = log_dir / f"acceptance_{uuid.uuid4().hex}.xml"
            command = (
                f'"{self._resolve_target_python()}" -m pytest -q -p no:cacheprovider '
                f'-c "{config_path}" --rootdir="{root}" --confcutdir="{root}" '
                f'--junitxml="{junit_path}" "{root}"'
            )
            if self.config.required_acceptance_files:
                command += " -o junit_family=xunit1"
            executor = LocalExecutor(
                root,
                policy=ExecutorPolicy(role="acceptance", write_allowlist=[], allow_shell=True),
                log_dir=log_dir,
                venv_path=self._effective_venv_path(),
                extra_env={
                    "PYTHONPATH": os.pathsep.join(
                        [str(self.workspace_root / "src"), str(self.workspace_root)]
                    ),
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
            )
            result = executor.run_shell(command, timeout_sec=self.config.timeout_sec)
        unchanged = digest() == before
        _, failed, report_error, _ = self._read_junit(
            junit_path, required_files=self.config.required_acceptance_files, report_root=root
        )
        if failed and result.ok:
            report_error = "JUnit reported failures despite a successful acceptance command."
        error = (
            (result.error or report_error)
            if unchanged
            else "Acceptance suite changed during execution."
        )
        return GateCheckResult(
            name="independent_acceptance",
            passed=result.ok and unchanged and not report_error,
            output=result.output,
            error=error or None,
            command=command,
            exit_code=result.exit_code,
            log_path=result.log_path,
            report_path=str(junit_path),
        ), before

    def _read_junit(
        self,
        path: Path,
        *,
        required_files: list[str] | None = None,
        report_root: Path | None = None,
    ) -> tuple[int | None, int | None, str, list[str]]:
        missing: list[str] = []
        try:
            cases = list(ET.parse(path).getroot().iter("testcase"))
            failed = sum(
                c.find("failure") is not None or c.find("error") is not None for c in cases
            )
            passed = sum(
                c.find("failure") is None and c.find("error") is None and c.find("skipped") is None
                for c in cases
            )
            error = (
                "No executed test cases in the pytest report."
                if passed + failed == 0 and self.config.require_tests
                else ""
            )
            if required_files and not failed:
                root = report_root or self.workspace_root
                executed = {
                    root / c.attrib["file"]
                    for c in cases
                    if c.get("file") and c.find("skipped") is None
                }
                missing = [rel for rel in required_files if root / rel not in executed]
                if missing:
                    error = f"No executed test cases for required files: {', '.join(missing)}"
            return passed, failed, error, missing
        except (OSError, ET.ParseError) as exc:
            return None, None, f"Missing or invalid structured pytest report: {exc}", []

    def verify(
        self,
        *,
        files_to_check: list[str] | None = None,
        scoped_test_files: list[str] | None = None,
    ) -> IntegrationGateReport:
        """Bind every verdict to the exact inputs and reject execution-time mutations."""
        before = workspace_manifest(self.workspace_root)
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            cwd=self.workspace_root,
            capture_output=True,
            text=True,
            **win_subprocess_kwargs(),
        )
        integrity = review_test_changes(
            self.workspace_root, self.baseline_sha, self.approved_test_files
        )
        if integrity:
            report = IntegrationGateReport(
                passed=False,
                failure_origin="test",
                combined_failure_output="\n".join(integrity),
                checks=[
                    GateCheckResult(
                        name="test_integrity", passed=False, output="\n".join(integrity)
                    )
                ],
            )
        else:
            report = self._verify(
                files_to_check=files_to_check, scoped_test_files=scoped_test_files
            )
        if report.passed and self.config.acceptance_test_dir:
            acceptance, digest = self._independent_acceptance()
            report.checks.append(acceptance)
            report.acceptance_digest = digest
            if not acceptance.passed:
                report.passed = False
                report.combined_failure_output += "\n[independent_acceptance] " + (
                    acceptance.error or acceptance.output
                )
        after = workspace_manifest(self.workspace_root)
        report.git_commit_sha = proc.stdout.strip() if proc.returncode == 0 else None
        report.input_digest = manifest_digest(before)
        report.output_digest = manifest_digest(after)
        if before != after:
            changed = sorted(
                p for p in before.keys() | after.keys() if before.get(p) != after.get(p)
            )
            msg = f"Verification commands changed source/tests/configuration: {changed}"
            report.checks.append(
                GateCheckResult(name="verification_integrity", passed=False, output=msg)
            )
            report.passed = False
            report.failure_origin = "test"
            report.combined_failure_output += "\n" + msg
        if not report.passed and report.failure_origin == "unknown":
            failed = [c for c in report.checks if not c.passed]
            diagnostics = (
                ruff_diagnostics(failed[0].output)
                if len(failed) == 1 and failed[0].name == "linter"
                else []
            )
            report.failure_origin = (
                "environment"
                if any(
                    environment_failure(c.output, c.exit_code)
                    for c in report.checks
                    if not c.passed
                )
                else "test"
                if report.missing_test_files
                or (diagnostics and all(self.layout.is_test(path) for _, path, _ in diagnostics))
                else "implementation"
            )
        return report

    def planned_static_checks(self) -> dict[str, str]:
        """Static checks this gate will run here (name -> command); shared with planning."""
        linter = self.config.linter_command
        typecheck = self.config.typecheck_command
        pyright_cmd = self.config.pyright_command
        project_file = self.workspace_root / "pyproject.toml"
        if self.config.use_project_checks and project_file.is_file():
            try:
                project_tools = tomllib.loads(project_file.read_text(encoding="utf-8")).get(
                    "tool", {}
                )
            except (OSError, tomllib.TOMLDecodeError):
                project_tools = {}
            python = self._resolve_target_python()
            if (
                linter is None
                and "ruff" in project_tools
                and self._target_has_module(python, "ruff")
            ):
                ruff_targets = [
                    d for d in self.layout.scan_roots() if (self.workspace_root / d).exists()
                ] or ["."]
                linter = f'"{python}" -m ruff check --no-fix --no-cache {" ".join(ruff_targets)}'
            mypy_cfg = project_tools.get("mypy")
            if (
                typecheck is None
                and isinstance(mypy_cfg, dict)
                and self._target_has_module(python, "mypy")
            ):
                has_mypy_targets = bool(
                    mypy_cfg.get("files") or mypy_cfg.get("packages") or mypy_cfg.get("modules")
                )
                mypy_target = (
                    ""
                    if has_mypy_targets
                    else (" src" if (self.workspace_root / "src").is_dir() else " .")
                )
                typecheck = f'"{python}" -m mypy --no-incremental{mypy_target}'
            # pyright: run when the project configures or declares it and it is installed, so
            # acceptance criteria that name it get deterministic evidence (not a worker's claim).
            if (
                pyright_cmd is None
                and (
                    "pyright" in project_tools
                    or (self.workspace_root / "pyrightconfig.json").is_file()
                    or "pyright" in declared_dev_requirements(self.workspace_root)
                )
                and self._target_has_module(python, "pyright")
            ):
                pyright_cmd = f'"{python}" -m pyright'
        planned = {"linter": linter, "typecheck": typecheck, "pyright": pyright_cmd}
        return {name: cmd for name, cmd in planned.items() if cmd}

    def verification_tools(self) -> set[str]:
        """Tool names whose results this gate produces as evidence (e.g. pytest, mypy)."""
        tools: set[str] = set()
        test_cmd = self.config.test_command
        if test_cmd is None or "pytest" in test_cmd:
            tools.add("pytest")
        for command in [*self.planned_static_checks().values(), test_cmd or ""]:
            tools.update(t for t in KNOWN_VERIFICATION_TOOLS if mentions_tool(command, t))
        return tools

    def _verify(
        self,
        *,
        files_to_check: list[str] | None = None,
        scoped_test_files: list[str] | None = None,
    ) -> IntegrationGateReport:
        """Execute all configured deterministic verification checks."""
        checks: list[GateCheckResult] = []
        passed_count: int | None = None
        failed_count: int | None = None

        # 1. Python AST syntax check
        if self.config.check_python_ast:
            py_files = self._collect_python_files(files_to_check)
            ast_res = self._check_python_ast(py_files)
            checks.append(ast_res)
            if not ast_res.passed:
                return IntegrationGateReport(
                    passed=False,
                    checks=checks,
                    combined_failure_output=ast_res.output or (ast_res.error or ""),
                )

        shell_exec = self._make_shell_executor()

        static = self.planned_static_checks()
        linter = static.get("linter")
        typecheck = static.get("typecheck")
        pyright_cmd = static.get("pyright")

        # 2. Optional Linter
        if linter:
            res = shell_exec.run_shell(linter, timeout_sec=self.config.timeout_sec)
            checks.append(
                GateCheckResult(
                    name="linter",
                    passed=res.ok,
                    output=res.output,
                    error=res.error,
                    exit_code=res.exit_code,
                    log_path=res.log_path,
                    command=linter,
                )
            )

        # 3. Optional Typecheck
        if typecheck:
            res = shell_exec.run_shell(typecheck, timeout_sec=self.config.timeout_sec)
            checks.append(
                GateCheckResult(
                    name="typecheck",
                    passed=res.ok,
                    output=res.output,
                    error=res.error,
                    exit_code=res.exit_code,
                    log_path=res.log_path,
                    command=typecheck,
                )
            )

        # 3b. Optional pyright (second type checker some projects require)
        if pyright_cmd:
            res = shell_exec.run_shell(pyright_cmd, timeout_sec=self.config.timeout_sec)
            checks.append(
                GateCheckResult(
                    name="pyright",
                    passed=res.ok,
                    output=res.output,
                    error=res.error,
                    exit_code=res.exit_code,
                    log_path=res.log_path,
                    command=pyright_cmd,
                )
            )

        # 4. Regression tests
        test_cmd = self.config.test_command
        junit_path: Path | None = None
        total_test_files = self._count_test_files()
        has_tests = total_test_files > 0
        required = self.config.required_test_files
        missing: list[str] = []
        if test_cmd is None and (has_tests or required):
            py_exe = self._resolve_target_python()
            valid_scoped: list[str] = []
            if scoped_test_files and total_test_files > 5:
                for rel in scoped_test_files:
                    norm = rel.replace("\\", "/").lstrip("./")
                    candidate = (self.workspace_root / norm).resolve()
                    if candidate.is_relative_to(self.workspace_root) and candidate.is_file():
                        valid_scoped.append(norm)
            if valid_scoped:
                targets = " ".join(f'"{t}"' for t in dict.fromkeys(valid_scoped))
                test_cmd = f'"{py_exe}" -m pytest -q {targets}'
            else:
                test_cmd = f'"{py_exe}" -m pytest -q'
            test_cmd += ' --rootdir=. --junitxml="{junit_path}"'
            if required:
                # xunit2 omits the file attribute. A passing unrelated test does not
                # establish that pytest collected and executed each node contract.
                test_cmd += " -o junit_family=xunit1"

        if test_cmd is not None and "{junit_path}" in test_cmd:
            report_dir = self.log_dir or self.workspace_root / ".agent_logs"
            report_dir.mkdir(parents=True, exist_ok=True)
            junit_path = report_dir / f"pytest_{uuid.uuid4().hex}.xml"
            test_cmd = test_cmd.replace("{junit_path}", str(junit_path))
            if "{required_tests}" in test_cmd:
                if any('"' in rel or "\n" in rel or "\r" in rel for rel in required):
                    raise ValueError("Invalid required test path")
                test_cmd = test_cmd.replace(
                    "{required_tests}", " ".join(f'"{rel}"' for rel in required)
                )

        if test_cmd is not None:
            res = shell_exec.run_shell(test_cmd, timeout_sec=self.config.timeout_sec)
            p_cnt, f_cnt = self._parse_pytest_counts(res.output)
            report_error = ""
            if junit_path is not None:
                p_cnt, f_cnt, report_error, missing = self._read_junit(
                    junit_path, required_files=required
                )
                if f_cnt and res.ok:
                    report_error = "JUnit reported failures despite a successful command."
            elif required:
                report_error = (
                    "Required tests need a structured report. Include {junit_path} in test_command."
                )
            passed_count = p_cnt
            failed_count = f_cnt if f_cnt is not None else (0 if res.ok else 1)
            checks.append(
                GateCheckResult(
                    name="regression_tests",
                    passed=res.ok and not report_error,
                    output=res.output,
                    error=res.error or report_error or None,
                    exit_code=res.exit_code,
                    log_path=res.log_path,
                    command=test_cmd,
                    report_path=str(junit_path) if junit_path is not None else None,
                )
            )
        elif self.config.require_tests:
            checks.append(
                GateCheckResult(
                    name="regression_tests",
                    passed=False,
                    error="No test files found in the test roots and require_tests=True.",
                    output="Create contract/acceptance tests in the test roots before completing the node.",
                )
            )

        all_passed = all(c.passed for c in checks)
        failure_parts: list[str] = []
        for c in checks:
            if not c.passed:
                part = f"[{c.name}] {c.error or 'FAILED'}"
                if c.output:
                    part += f"\n{c.output}"
                failure_parts.append(part)

        return IntegrationGateReport(
            passed=all_passed,
            checks=checks,
            passed_test_count=passed_count,
            failed_test_count=failed_count,
            verified_test_files=list(required) if all_passed else [],
            missing_test_files=missing,
            combined_failure_output="\n\n".join(failure_parts),
        )
