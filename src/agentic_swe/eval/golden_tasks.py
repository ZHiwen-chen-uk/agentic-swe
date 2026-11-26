"""Starter Golden Task benchmark suite for evaluating Agentic SWE pipelines."""

from __future__ import annotations

from agentic_swe.eval.models import GoldenTask


def default_golden_tasks() -> list[GoldenTask]:
    """Return a compact, self-contained golden benchmark suite with held-out grading tests."""
    return [
        GoldenTask(
            task_id="golden_calc_bugfix",
            title="Fix division-by-zero & subtraction bug in calculator",
            goal=(
                "Fix src/calc.py so subtract(a, b) returns a - b and safe_divide(a, b) "
                "raises ValueError when b == 0 instead of ZeroDivisionError."
            ),
            setup_files={
                "src/calc.py": (
                    "def subtract(a: float, b: float) -> float:\n"
                    "    return a + b\n\n"
                    "def safe_divide(a: float, b: float) -> float:\n"
                    "    return a / b\n"
                ),
                "tests/test_calc.py": (
                    "from calc import subtract\n\n"
                    "def test_smoke():\n"
                    "    assert callable(subtract)\n"
                ),
            },
            eval_tests={
                "tests/test_eval_hidden_calc.py": (
                    "import pytest\n"
                    "from calc import safe_divide, subtract\n\n"
                    "def test_hidden_subtract():\n"
                    "    assert subtract(10, 3) == 7\n"
                    "    assert subtract(-2, 5) == -7\n\n"
                    "def test_hidden_safe_divide():\n"
                    "    assert safe_divide(10, 2) == 5.0\n"
                    "    with pytest.raises(ValueError):\n"
                    "        safe_divide(1, 0)\n"
                )
            },
            tags=["bugfix", "python"],
            budget_usd=0.50,
            max_fix_rounds=3,
        ),
        GoldenTask(
            task_id="golden_slug_feature",
            title="Implement slugify utility with Unicode & whitespace normalization",
            goal=(
                "Create src/slug.py exporting slugify(text: str) -> str that lowercases ASCII text, "
                "replaces runs of non-alphanumeric chars with '-', and strips leading/trailing hyphens."
            ),
            setup_files={
                "src/__init__.py": "",
                "tests/__init__.py": "",
            },
            eval_tests={
                "tests/test_eval_hidden_slug.py": (
                    "from slug import slugify\n\n"
                    "def test_hidden_slugify_basic():\n"
                    "    assert slugify('Hello, World! 2026') == 'hello-world-2026'\n"
                    "    assert slugify('  ---foo___bar---  ') == 'foo-bar'\n"
                    "    assert slugify('') == ''\n"
                )
            },
            tags=["feature", "string"],
            budget_usd=0.50,
            max_fix_rounds=3,
        ),
    ]
