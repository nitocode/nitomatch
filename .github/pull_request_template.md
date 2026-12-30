## What and why

<!-- What does this change, and which problem does it solve? Link the issue: "Fixes #…" -->

## How it was checked

- [ ] `npm run format`, `npm run build` and `npm run build:site` (frontend)
- [ ] `ruff format .`, `ruff check .` and `python -m pytest -q tests` (backend)
- [ ] Tried in the app (describe the video / steps), or not needed
- [ ] Detection or scoring change: results on test videos before / after (rallies, score edits)

## Checklist

- [ ] User-facing texts in French **and** English
- [ ] A change users see has its file in `changelog.d/` (`CHANGELOG.md` untouched)
- [ ] Texts drawn on a video follow the language chosen for the video, not the interface's (`docs/development.md`)
- [ ] No videos, analyses, model weights or secrets committed
- [ ] Badminton workflow still works
- [ ] New dependencies or models: licence allows commercial use, listed in `THIRD_PARTY_NOTICES.md`
- [ ] Every commit is signed off (`git commit -s`): I may submit this under the AGPL-3.0 (see `CONTRIBUTING.md`)
- [ ] The title follows the commit convention: `type(scope): description` (see `CONTRIBUTING.md`)
