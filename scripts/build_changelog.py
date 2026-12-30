"""Move the entries of changelog.d/ into the "Unreleased" section of CHANGELOG.md.

Run by a maintainer at release time. Each pull request adds its own file, so that two of
them never edit the same lines (changelog.d/README.md).
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KINDS = {"added": "Added", "changed": "Changed", "fixed": "Fixed"}


def build(changelog: str, entries: dict[str, list[str]]) -> str:
    """The changelog with the entries at the top of their "Unreleased" subsections."""
    head, found, rest = changelog.partition("## [Unreleased]\n")
    if not found:
        raise ValueError('CHANGELOG.md has no "## [Unreleased]" section')
    end = re.search(r"^## ", rest, re.M)
    section, older = (rest[: end.start()], rest[end.start() :]) if end else (rest, "")
    for kind, title in KINDS.items():
        if not entries.get(kind):
            continue
        text = "\n".join(entry.strip() for entry in entries[kind]) + "\n"
        heading = f"### {title}\n\n"
        if heading in section:
            section = section.replace(heading, heading + text, 1)
        else:
            section = f"{section.rstrip()}\n\n{heading}{text}\n"
    return head + found + section + older


def main(root: Path = ROOT) -> int:
    files = sorted(p for p in (root / "changelog.d").glob("*.md") if p.name != "README.md")
    entries: dict[str, list[str]] = {}
    for path in files:
        kind = path.name.split(".")[-2]
        if kind not in KINDS:
            print(f"{path.name}: the name must end in .added.md, .changed.md or .fixed.md")
            return 1
        entries.setdefault(kind, []).append(path.read_text(encoding="utf-8"))
    changelog = root / "CHANGELOG.md"
    changelog.write_text(build(changelog.read_text(encoding="utf-8"), entries), encoding="utf-8")
    for path in files:
        path.unlink()
    print(f"{len(files)} entries moved to CHANGELOG.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
