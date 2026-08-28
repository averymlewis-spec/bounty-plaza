#!/usr/bin/env python3
"""
Regression tests for the bounty-plaza scoring pipeline (scripts/score.py).

These pin down the reproducible client problem in THIS repo: the evaluator
crashes / false-vetoes submissions instead of reporting a score. They assert
the *expected* (correct) behaviour and FAIL against the current implementation,
demonstrating the bug WITHOUT touching implementation code.

Run:
    cd <repo>
    python -m pytest tests/test_score_regression.py -v
"""
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import score  # noqa: E402


def _load_evaluator():
    import importlib
    importlib.reload(score)
    return score


def _write_fixture(tmp_path: Path):
    """A tiny legitimate dodge-roll fix as the submission under test."""
    fix = tmp_path / "fix.py"
    fix.write_text(
        "def dodge_roll(mob, direction):\n"
        "    if not mob:\n"
        "        return False\n"
        "    mob.move(direction)\n"
        "    mob.immune_until = mob.time + 2\n"
        "    return True\n",
        encoding="utf-8",
    )
    (tmp_path / "test_fix.py").write_text(
        "import sys\n"
        "sys.path.insert(0, '" + str(tmp_path) + "')\n"
        "import fix\n"
        "\n"
        "class Mob:\n"
        "    def __init__(self):\n"
        "        self.moved = None\n"
        "        self.immune_until = None\n"
        "        self.time = 10\n"
        "    def move(self, d):\n"
        "        self.moved = d\n"
        "\n"
        "def test_dodge_roll_grants_immunity_and_moves():\n"
        "    m = Mob()\n"
        "    assert fix.dodge_roll(m, 'north') is True\n"
        "    assert m.moved == 'north'\n"
        "    assert m.immune_until == 12\n",
        encoding="utf-8",
    )
    return fix


# ---------------------------------------------------------------------------
# Bug 1: every dimension dict in `details` must carry a `weight` key.
#         The failfast security path currently omits it -> KeyError in main().
# ---------------------------------------------------------------------------
def test_details_dimensions_all_carry_weight_on_violation_path(tmp_path):
    s = _load_evaluator()
    fix = _write_fixture(tmp_path)

    original_ast = s.check_ast_cheating
    s.check_ast_cheating = lambda code: ["fake: direct return hardcoded"]
    try:
        s.check_bandit = lambda code_file: []
        result = s.evaluate(str(fix), str(tmp_path))
    finally:
        s.check_ast_cheating = original_ast

    assert result["cheating_detected"] is True
    assert result["score"] == 0
    for dim, data in result["details"].items():
        assert "weight" in data, (
            f"Dimension '{dim}' missing 'weight' key: {data!r} "
            "-- main() will crash with KeyError: 'weight'"
        )


# ---------------------------------------------------------------------------
# Bug 2: a missing `bandit` CLI must NOT be treated as a cheating/security
#         violation (score 0 veto). It should degrade gracefully.
# ---------------------------------------------------------------------------
def test_missing_bandit_cli_does_not_false_veto_clean_submission(tmp_path, monkeypatch):
    s = _load_evaluator()
    fix = _write_fixture(tmp_path)

    _orig_run = subprocess.run

    def _fake_run(*a, **k):
        cmd = a[0] if a else k.get("args")
        if cmd and "bandit" in str(cmd[0]):
            raise FileNotFoundError("command not found: bandit")
        return _orig_run(*a, **k)

    # Do NOT patch check_bandit: let its own FileNotFoundError branch fire
    # exactly as it does in production (CLI missing on PATH).
    monkeypatch.setattr(subprocess, "run", _fake_run)

    result = s.evaluate(str(fix), str(tmp_path))

    assert result["cheating_detected"] is False, (
        "False cheater detection from missing bandit CLI -- "
        f"violations={result['violations']}"
    )
    assert result["details"]["correctness"]["score"] == 40, (
        "Clean submission lost correctness points because bandit CLI was missing"
    )


# ---------------------------------------------------------------------------
# Bug 3: main()'s print loop must never crash with KeyError('weight') on the
#         failfast security path. We drive the *real* production failfast path
#         (evaluate() returning cheating_detected=True with score 0) and then
#         replay main()'s actual print loop against the produced details,
#         asserting it completes without KeyError.
# ---------------------------------------------------------------------------
def test_main_print_loop_does_not_crash_on_failfast_security_path(tmp_path, capsys):
    s = _load_evaluator()
    fix = _write_fixture(tmp_path)

    original_ast = s.check_ast_cheating
    s.check_ast_cheating = lambda code: ["fake: direct return hardcoded"]
    s.check_bandit = lambda code_file: []
    try:
        result = s.evaluate(str(fix), str(tmp_path))
    finally:
        s.check_ast_cheating = original_ast

    # The real failfast path must carry 'weight' on every dimension.
    for dim, data in result["details"].items():
        assert "weight" in data, f"Dimension '{dim}' missing 'weight': {data!r}"

    # Replay main()'s actual print loop verbatim against the real result.
    # If any dimension lacks 'weight' this raises KeyError -> test fails.
    try:
        for dim, data in result["details"].items():
            bar = "#" * (data["score"] // 2) + "-" * (10 - data["score"] // 2)
            _ = data["weight"]  # original main() does exactly this
    except KeyError as e:
        raise AssertionError(
            f"main() print loop crashes with KeyError: {e} on dimension '{dim}' "
            f"(entry={data!r}). CLI aborts before printing a verdict."
        )
