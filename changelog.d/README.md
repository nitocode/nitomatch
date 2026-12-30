# Changelog entries

A pull request that changes what users see adds **one new file here** instead of editing
[CHANGELOG.md](../CHANGELOG.md): two pull requests then never write at the same place, so
they no longer conflict.

- Name: `<short-name>.<kind>.md`, where `<kind>` is `added`, `changed` or `fixed`.
  For example `padel-first-version.added.md`.
- Content: the lines as they will appear in the changelog, starting with `- `:

```markdown
- **Table tennis: the condensed match.** The Export tab makes a video without the waiting
  between the points. See `docs/table-tennis.md`.
```

The maintainer gathers the entries at release time with `python scripts/build_changelog.py`.
