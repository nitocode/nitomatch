"""The commit convention checked in CI (scripts/check_commit_message.py)."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_commit_message.py"
spec = importlib.util.spec_from_file_location("check_commit_message", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


@pytest.mark.parametrize(
    "message",
    [
        "fix(score): keep the server after a let",
        "feat(cli): ask for the court corners in a window",
        "docs: explain the AMD build on Windows",
        "feat(cli)!: rename --seconds to --end",
        "build(deps): bump numpy from 2.5.5 to 2.5.6 in /backend",
        "chore(ci): run the tests on Python 3.13\n\nThe body can be anything. Really.",
        "fix(hud): HUD video keeps its audio",
        # Dependabot writes its own capital letter
        "build(deps): Bump vue from 3.5.41 to 3.5.46 in /frontend",
        # written by git itself
        "Merge branch 'main' into feat/cli",
        'Revert "fix(score): keep the server after a let"',
    ],
)
def test_accepted(message):
    assert check.problem(message) is None


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        ("Keep setup buttons in place", "type(scope)"),
        ("fixed(score): keep the server", "type(scope)"),
        ("fix(Score): keep the server", "type(scope)"),
        ("fix(score) keep the server", "type(scope)"),
        ("fix(score):keep the server", "type(scope)"),
        ("fix(score): keep the server.", "final dot"),
        ("fix: " + "x" * 120, "characters long"),
        ("", "type(scope)"),
    ],
)
def test_refused(message, reason):
    assert reason in check.problem(message)
