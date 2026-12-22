"""Gate command for benchmark workspaces: run changed tests and declared node contracts.

Running a whole upstream suite (Django, SymPy) on every gate is far too slow, and Django's
suite is not driven by pytest at all. This script is executed by the *target* interpreter,
which may be as old as Python 3.6, so it deliberately avoids newer syntax.

Usage: python bench_test_runner.py --base <sha> --runner pytest|django
       [--junitxml <report.xml>] [--required <test_file> ...]
"""

import argparse
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET


def _git_lines(args):
    # `universal_newlines`: the target interpreter may be 3.6, which has no `text=`.
    out = subprocess.run(
        ["git"] + args,
        stdout=subprocess.PIPE,
        universal_newlines=True,  # noqa: UP021
        check=False,
    ).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def is_test_path(path):
    parts = path.replace("\\", "/").split("/")
    name = parts[-1]
    return (
        parts[0] in ("tests", "testing")
        or "tests" in parts[:-1]
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "tests.py"
    )


def changed_test_files(base):
    paths = _git_lines(["diff", "--name-only", base])
    paths += _git_lines(["ls-files", "--others", "--exclude-standard"])
    seen = []
    for path in paths:
        if (
            path.endswith(".py")
            and is_test_path(path)
            and os.path.isfile(path)
            and os.path.basename(path) not in ("__init__.py", "conftest.py")
            and path not in seen
        ):
            seen.append(path)
    return seen


def django_label(path):
    rel = path.replace("\\", "/")
    # No str.removeprefix/removesuffix: they need Python 3.9.
    if rel.startswith("tests/"):  # noqa: FURB188
        rel = rel[len("tests/") :]
    if rel.endswith(".py"):  # noqa: FURB188
        rel = rel[:-3]
    return rel.replace("/", ".")


def _django_report(command, files, junit_path):
    """One runner invocation per module ties Django's unittest summary to a real file."""
    suite = ET.Element("testsuite", name="django")
    failed = False
    for path in files:
        label = django_label(path)
        result = subprocess.run(
            command + [label],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,  # noqa: UP021 - target can be Python 3.6
            check=False,
        )
        print(result.stdout, flush=True)
        case = ET.SubElement(suite, "testcase", file=path, name=label)
        counts = re.findall(r"^Ran (\d+) tests? in ", result.stdout, re.MULTILINE)
        outcomes = re.findall(r"^OK(?: \(([^)]*)\))?$", result.stdout, re.MULTILINE)
        if result.returncode or not counts or not outcomes:
            ET.SubElement(case, "failure", message="Missing or failing Django test result")
            failed = True
            continue
        skipped = re.search(r"skipped=(\d+)", outcomes[-1])
        if int(counts[-1]) <= (int(skipped.group(1)) if skipped else 0):
            ET.SubElement(case, "skipped", message="No Django tests executed")
    ET.ElementTree(suite).write(junit_path, encoding="utf-8", xml_declaration=True)
    return int(failed)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--runner", choices=("pytest", "django"), default="pytest")
    parser.add_argument("--junitxml")
    parser.add_argument("--required", nargs="*", default=[])
    args = parser.parse_args(argv)

    # Fail rather than pass vacuously: in benchmark mode this gate is the authority on whether
    # a node is verified, so it must actually have run a regression test.
    files = changed_test_files(args.base)
    # An explicit node contract may also name an existing, unchanged regression test.
    for raw in args.required:
        path = os.path.normpath(raw).replace("\\", "/")
        if (
            not path.endswith(".py")
            or path.startswith(("../", "-"))
            or os.path.isabs(path)
            or os.path.splitdrive(path)[0]
            or not os.path.isfile(path)
            or os.path.commonpath([os.getcwd(), os.path.realpath(path)]) != os.getcwd()
        ):
            print("bench_test_runner: missing or invalid required test file: " + path)
            return 1
        if path not in files:
            files.append(path)
    if not files:
        print(
            "bench_test_runner: no new or changed test files. Add a regression test that "
            "fails before the fix and passes after it."
        )
        return 1
    if args.runner == "django":
        modules = [p for p in files if p.replace("\\", "/").startswith("tests/")]
        if not modules:
            print(
                "bench_test_runner: Django tests must live under tests/<app>/; none found "
                "among the changed test files."
            )
            return 1
        cmd = [
            sys.executable,
            "tests/runtests.py",
            "--settings=test_sqlite",
            "--parallel",
            "1",
            "--verbosity",
            "2",
        ]
        if args.junitxml:
            return _django_report(cmd, modules, args.junitxml)
        cmd += [django_label(path) for path in modules]
    else:
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rfE"]
        if args.junitxml:
            cmd += ["--rootdir=.", "--junitxml", args.junitxml, "-o", "junit_family=xunit1"]
        cmd += ["--"] + files
    print("bench_test_runner: " + " ".join(cmd))
    sys.stdout.flush()
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
