"""Tests for error normalization, fingerprinting, and LoopCircuitBreaker fuses."""

from __future__ import annotations

from agentic_swe.core.circuit_breaker import (
    CircuitBreakerConfig,
    LoopCircuitBreaker,
    compute_error_fingerprint,
    normalize_error_text,
)


def test_error_normalization_strips_volatile_paths_timestamps_addrs_and_lines() -> None:
    err_win = (
        "\x1b[31m2026-11-25T20:10:01.123Z FAILED tests/test_calc.py::test_div\x1b[0m\n"
        '  File "C:\\Users\\Ember\\AppData\\Local\\Temp\\pytest-12\\src\\calc.py", line 14, in divide\n'
        "    obj = <Calc object at 0x7f8a1234abcd> pid=4421\n"
        "ZeroDivisionError: division by zero\n"
        "=== 1 failed in 0.19s ===\n"
    )
    err_posix = (
        "2026-11-25 22:45:59.999 FAILED tests/test_calc.py::test_div\n"
        '  File "/tmp/run_999/workspace/src/calc.py", line 87, in divide\n'
        "    obj = <Calc object at 0x1000deadbeef> pid=99812\n"
        "ZeroDivisionError: division by zero\n"
        "=== 1 failed in 2.41s ===\n"
    )
    err_different = (
        "FAILED tests/test_calc.py::test_add\n"
        "E   AssertionError: assert 4 == 5\n"
    )

    fp1 = compute_error_fingerprint(err_win)
    fp2 = compute_error_fingerprint(err_posix)
    fp3 = compute_error_fingerprint(err_different)

    assert fp1.fingerprint_id == fp2.fingerprint_id
    assert fp1.fingerprint_id != fp3.fingerprint_id
    assert fp1.category == "runtime"
    assert fp3.category == "assertion"

    norm = normalize_error_text(err_win)
    assert "0x7f8a1234abcd" not in norm
    assert "C:\\Users\\Ember" not in norm
    assert "2026-11-25" not in norm


def test_circuit_breaker_consecutive_repeated_error() -> None:
    breaker = LoopCircuitBreaker(
        CircuitBreakerConfig(max_fix_rounds=6, max_consecutive_same_error=3)
    )

    d1 = breaker.record_failure('File "C:\\a\\src\\x.py", line 10\nValueError: bad', diff_hash="d1")
    d2 = breaker.record_failure('File "D:\\b\\src\\x.py", line 18\nValueError: bad', diff_hash="d2")
    d3 = breaker.record_failure('File "/tmp/c/src/x.py", line 42\nValueError: bad', diff_hash="d3")

    assert not d1.tripped
    assert not d2.tripped
    assert d3.tripped is True
    assert d3.reason == "repeated_error"
    assert d3.recommended_action == "replan"


def test_circuit_breaker_oscillation_cycles_aba_and_abca() -> None:
    # 1. Classic A -> B -> A oscillation
    b_aba = LoopCircuitBreaker(
        CircuitBreakerConfig(max_fix_rounds=6, max_consecutive_same_error=3, oscillation_window=6)
    )
    assert not b_aba.record_failure("AssertionError: assert 1 == 2", diff_hash="d1").tripped
    assert not b_aba.record_failure("TypeError: expected str got int", diff_hash="d2").tripped
    d3 = b_aba.record_failure("AssertionError: assert 1 == 2", diff_hash="d3")
    assert d3.tripped is True
    assert d3.reason == "oscillation_cycle"
    assert d3.recommended_action == "replan"
    assert "->" in d3.evidence

    # 2. Longer A -> B -> C -> A oscillation within window
    b_abca = LoopCircuitBreaker(
        CircuitBreakerConfig(max_fix_rounds=8, max_consecutive_same_error=3, oscillation_window=6)
    )
    assert not b_abca.record_failure("KeyError: 'alpha'", diff_hash="d1").tripped
    assert not b_abca.record_failure("ValueError: beta", diff_hash="d2").tripped
    assert not b_abca.record_failure("IndexError: gamma", diff_hash="d3").tripped
    d4 = b_abca.record_failure("KeyError: 'alpha'", diff_hash="d4")
    assert d4.tripped is True
    assert d4.reason == "oscillation_cycle"


def test_circuit_breaker_no_progress_churn_max_rounds_and_timeout() -> None:
    # 1. Identical workspace diff_hash across consecutive rounds -> churn!
    b_churn = LoopCircuitBreaker(
        CircuitBreakerConfig(max_fix_rounds=6, max_no_progress_rounds=2)
    )
    assert not b_churn.record_failure("AssertionError: err 1", diff_hash="same_diff").tripped
    d_churn = b_churn.record_failure("AssertionError: err 2", diff_hash="same_diff")
    assert d_churn.tripped is True
    assert d_churn.reason == "no_progress_churn"

    # 2. Reverted workspace diff state cycle (d1 -> d2 -> d1) even with new errors -> churn!
    b_revert = LoopCircuitBreaker(
        CircuitBreakerConfig(max_fix_rounds=6, max_no_progress_rounds=3, oscillation_window=6)
    )
    assert not b_revert.record_failure("AssertionError: e1", diff_hash="diff_1").tripped
    assert not b_revert.record_failure("AssertionError: e2", diff_hash="diff_2").tripped
    d_rev = b_revert.record_failure("AssertionError: e3", diff_hash="diff_1")
    assert d_rev.tripped is True
    assert d_rev.reason == "no_progress_churn"

    # 3. Max fix rounds
    b_rounds = LoopCircuitBreaker(CircuitBreakerConfig(max_fix_rounds=2))
    assert not b_rounds.record_failure("AssertionError: e1", diff_hash="d1").tripped
    d_max = b_rounds.record_failure("AssertionError: e2", diff_hash="d2")
    assert d_max.tripped is True
    assert d_max.reason == "max_fix_rounds"

    # 4. Deterministic wall-clock timeout -> escalate_human
    now = [100.0]
    b_time = LoopCircuitBreaker(
        CircuitBreakerConfig(max_node_duration_sec=30.0),
        clock_fn=lambda: now[0],
    )
    now[0] = 145.0
    d_to = b_time.record_failure("AssertionError: slow", diff_hash="d1")
    assert d_to.tripped is True
    assert d_to.reason == "timeout"
    assert d_to.recommended_action == "escalate_human"
