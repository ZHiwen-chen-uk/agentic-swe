"""Gate test command for benchmark workspaces: run only the tests the agents changed or added.

Running a whole upstream suite (Django, SymPy) on every gate is far too slow, and Django's
suite is not driven by pytest at all. This script is executed by the *target* interpreter,
which may be as old as Python 3.6, so it deliberately avoids newer syntax.

Usage: python bench_test_runner.py --base <sha> --runner pytest|django
"""

import argparse
import os
import subprocess
import sys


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


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--runner", choices=("pytest", "django"), default="pytest")
    args = parser.parse_args(argv)

    # Fail rather than pass vacuously: in benchmark mode this gate is the authority on whether
    # a node is verified, so it must actually have run a regression test.
    files = changed_test_files(args.base)
    if not files:
        print(
            "bench_test_runner: no new or changed test files. Add a regression test that "
            "fails before the fix and passes after it."
        )
        return 1
    if args.runner == "django":
        labels = [django_label(p) for p in files if p.replace("\\", "/").startswith("tests/")]
        if not labels:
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
        ] + labels
    else:
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rfE"] + files
    print("bench_test_runner: " + " ".join(cmd))
    sys.stdout.flush()
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
