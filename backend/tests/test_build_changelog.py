"""The release script that gathers changelog.d/ into CHANGELOG.md."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_changelog.py"
spec = importlib.util.spec_from_file_location("build_changelog", SCRIPT)
build_changelog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_changelog)


def test_entries_go_to_their_unreleased_subsection(tmp_path):
    (tmp_path / "CHANGELOG.md").write_text(
        "# Changelog\n\n## [Unreleased]\n\n### Added\n\n- old\n\n## [0.1.0]\n\n### Fixed\n\n- done\n",
        encoding="utf-8",
    )
    notes = tmp_path / "changelog.d"
    notes.mkdir()
    (notes / "README.md").write_text("how to", encoding="utf-8")
    (notes / "a.added.md").write_text("- new\n", encoding="utf-8")
    (notes / "b.fixed.md").write_text("- repaired\n", encoding="utf-8")

    assert build_changelog.main(tmp_path) == 0

    text = (tmp_path / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "### Added\n\n- new\n- old\n" in text
    assert text.index("### Fixed\n\n- repaired") < text.index("## [0.1.0]")
    assert [p.name for p in notes.iterdir()] == ["README.md"]
