"""Deterministic Integration Verification Gate executed before every Git checkpoint.

Verifies code integrity independent of Tester LLM claims:
1. Python AST syntax check across src/ and tests/.
2. Optional deterministic linter (e.g., ruff check).
3. Optional deterministic typechecker (e.g., mypy).
4. Real regression test execution via hardened LocalExecutor.run_shell.
"""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path

from pydantic import BaseModel, Field

from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.schemas import ExecutorPolicy
from agentic_swe.tools.scrubber import resolve_console_python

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


class IntegrationGateConfig(BaseModel):
    """Configuration for deterministic post-node verification checks."""

    check_python_ast: bool = True
    linter_command: str | None = None
    typecheck_command: str | None = None
    test_command: str | None = None
    require_tests: bool = True
    timeout_sec: float = Field(default=180.0, gt=0.0)


class IntegrationGateReport(BaseModel):
    """Aggregate report from IntegrationGate.verify()."""

    passed: bool
    checks: list[GateCheckResult] = Field(default_factory=list)
    passed_test_count: int | None = None
    failed_test_count: int | None = None
    combined_failure_output: str = ""


class IntegrationGate:
    """Runs deterministic static & regression checks before checkpoint commit."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        config: IntegrationGateConfig | None = None,
        log_dir: str | Path | None = None,
        venv_path: str | Path | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.config = config or IntegrationGateConfig()
        self.log_dir = Path(log_dir).resolve() if log_dir is not None else None
        self.venv_path = Path(venv_path).resolve() if venv_path is not None else None

    def _collect_python_files(self, roots: list[str] | None = None) -> list[Path]:
        target_roots = roots or ["src", "tests"]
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
                syntax_errors.append(
                    f"SyntaxError in {rel}, line {exc.lineno or 0}: {exc.msg}"
                )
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
        tests_dir = self.workspace_root / "tests"
        if not tests_dir.is_dir():
            return 0
        count = 0
        for _, dirs, filenames in os.walk(tests_dir):
            dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
            for fname in filenames:
                if fname.endswith(".py") and (
                    fname.startswith("test_") or fname.endswith("_test.py")
                ):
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
        passed_matches = _PASSED_RE.findall(output)
        failed_matches = _FAILED_RE.findall(output)
        passed_cnt = sum(int(m) for m in passed_matches) if passed_matches else None
        failed_cnt = sum(int(m) for m in failed_matches) if failed_matches else None
        return passed_cnt, failed_cnt

    def verify(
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

        # 2. Optional Linter
        if self.config.linter_command:
            res = shell_exec.run_shell(
                self.config.linter_command, timeout_sec=self.config.timeout_sec
            )
            checks.append(
                GateCheckResult(
                    name="linter",
                    passed=res.ok,
                    output=res.output,
                    error=res.error,
                    exit_code=res.exit_code,
                    log_path=res.log_path,
                )
            )

        # 3. Optional Typecheck
        if self.config.typecheck_command:
            res = shell_exec.run_shell(
                self.config.typecheck_command, timeout_sec=self.config.timeout_sec
            )
            checks.append(
                GateCheckResult(
                    name="typecheck",
                    passed=res.ok,
                    output=res.output,
                    error=res.error,
                    exit_code=res.exit_code,
                    log_path=res.log_path,
                )
            )

        # 4. Regression tests
        test_cmd = self.config.test_command
        total_test_files = self._count_test_files()
        has_tests = total_test_files > 0
        if test_cmd is None and has_tests:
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

        if test_cmd is not None:
            res = shell_exec.run_shell(test_cmd, timeout_sec=self.config.timeout_sec)
            p_cnt, f_cnt = self._parse_pytest_counts(res.output)
            passed_count = p_cnt
            failed_count = f_cnt if f_cnt is not None else (0 if res.ok else 1)
            checks.append(
                GateCheckResult(
                    name="regression_tests",
                    passed=res.ok,
                    output=res.output,
                    error=res.error,
                    exit_code=res.exit_code,
                    log_path=res.log_path,
                )
            )
        elif self.config.require_tests:
            checks.append(
                GateCheckResult(
                    name="regression_tests",
                    passed=False,
                    error="No test files found under 'tests/' and require_tests=True.",
                    output="Create contract/acceptance tests under tests/ before completing the node.",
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
            combined_failure_output="\n\n".join(failure_parts),
        )
