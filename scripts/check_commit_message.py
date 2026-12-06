"""Check that a commit message or a pull request title follows the project's convention.

    python scripts/check_commit_message.py "fix(score): keep the server after a let"
    python scripts/check_commit_message.py --file .git/COMMIT_EDITMSG     # as a commit-msg hook

The convention is Conventional Commits, as Commitizen writes it (CONTRIBUTING.md):

    type(scope): description

Only the first line is checked. Standard library only.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

TYPES = ("feat", "fix", "docs", "style", "refactor", "perf", "test", "build", "ci", "chore", "revert")
MAX_LENGTH = 100
PATTERN = re.compile(
    rf"^(?P<type>{'|'.join(TYPES)})(\((?P<scope>[a-z0-9][a-z0-9_./-]*)\))?(?P<breaking>!)?: (?P<subject>.+)$"
)
# written by git itself, never by a person
GENERATED = re.compile(r"^(Merge |Revert \"|fixup! |squash! )")


def problem(message: str) -> str | None:
    """Why the first line of this message is refused, or None when it is fine."""
    lines = message.strip().splitlines()
    title = lines[0].strip() if lines else ""
    if GENERATED.match(title):
        return None
    match = PATTERN.match(title)
    if match is None:
        return f'expected "type(scope): description", with a type among: {", ".join(TYPES)}'
    subject = match["subject"]
    if subject != subject.strip() or subject.endswith("."):
        return "the description has no space around it and no final dot"
    if len(title) > MAX_LENGTH:
        return f"the first line is {len(title)} characters long ({MAX_LENGTH} at most)"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("message", nargs="?", help="the message or title to check")
    parser.add_argument("--file", type=Path, help="read the message from a file (git's commit-msg hook)")
    args = parser.parse_args()
    if args.file:
        message = args.file.read_text(encoding="utf-8")
    elif args.message is not None:
        message = args.message
    else:
        parser.error("give a message or --file")
    reason = problem(message)
    if reason is None:
        return 0
    first = (message.strip().splitlines() or [""])[0]
    print(
        f"Commit convention not followed: {first!r}\n  {reason}\n  Example: fix(score): keep the server after a let",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
