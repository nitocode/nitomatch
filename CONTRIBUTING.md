# Contributing to NitoMatch

Thanks for helping! NitoMatch analyses sport videos locally (badminton and five-a-side
football today, more sports later). Issues and pull request discussions can be written in English or
French; code, comments and documentation are in English.

## Ways to help

- **Report a bug** or a wrong analysis (open an issue: OS, GPU, what you did, what you
  expected; a short clip helps a lot if you can share it).
- **Test videos with a score sheet**: the best way to improve rally and score detection.
  Only share videos you filmed or have the right to share, and ask the people in them.
- **Coaching rules and translations**: `knowledge/*.yaml` and `frontend/src/i18n/`.
- **Code**: fixes, performance, new HUD elements, and new sports
  ([docs/architecture.md](docs/architecture.md)) — open an issue first for anything large. A new sport
  shows the time its analysis still takes, as the others do.

## How changes get in

1. **Fork** the repository and create a branch from `main` (`fix/…`, `feat/…`).
2. Make the change, with tests when it touches logic that can be tested without a GPU.
3. Open a **pull request** against `main` and fill in the template. If users see the change, add a
   file to [changelog.d/](changelog.d/README.md); do not edit `CHANGELOG.md`.
4. CI must pass (formatting, frontend type-check and build, Python lint, backend tests). A maintainer (see
   `.github/CODEOWNERS`) reviews it; `main` is protected: nobody pushes to it directly.
5. PRs are **squash-merged**: the PR title becomes the commit message, so it follows the
   commit convention below (CI checks it).

### Commit messages

Commits and pull request titles follow [Conventional Commits](https://www.conventionalcommits.org/),
the format [Commitizen](https://commitizen-tools.github.io/commitizen/) writes:

```
type(scope): short description in the imperative, lower case, no final dot
```

- **type**: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`,
  `chore` or `revert`;
- **scope** (optional): the part touched, for example `engine`, `shuttle`, `score`, `hud`,
  `cli`, `app`, `site`, `docs`, `install`;
- a `!` before the colon marks a breaking change (`feat(cli)!: …`).

Examples: `fix(score): keep the server after a let`, `feat(cli): ask for the court corners
in a window`, `docs(install): explain the AMD build on Windows`.

`pip install commitizen` then `cz commit` writes the message for you, and
`python scripts/check_commit_message.py "your title"` checks one.

### Licence of contributions

NitoMatch is released under the [AGPL-3.0](LICENSE). By opening a pull request you agree
that your contribution is released under the same licence; you keep the copyright on your
work. The name and logo are covered by the [trademark policy](TRADEMARKS.md).

**Sign your commits off.** Every commit of a pull request ends with a `Signed-off-by`
line, which `git commit -s` adds from your git name and e-mail (a GitHub noreply address
is fine):

```
Signed-off-by: Your Name <you@example.org>
```

With that line you certify the [Developer Certificate of Origin 1.1](https://developercertificate.org/):
in short, that you wrote the change or have the right to submit it under the project's
licence. For example, that it does not belong to your employer, and that it was not copied
from code, a model or data whose licence does not allow it. You give nothing up: this is
not a copyright assignment, your contribution stays yours and stays under the AGPL-3.0.

A line was forgotten: `git commit --amend -s` adds it to the last commit, and
`git rebase --signoff main` to every commit of a branch.

## Development setup

Follow [docs/install.md](docs/install.md), then:

```bash
# Python formatting and lint, from the repository root (pip install "ruff>=0.17,<0.18")
ruff format . && ruff check .
# backend tests (no GPU or models needed)
cd backend && .venv/bin/python -m pip install pytest && .venv/bin/python -m pytest -q tests
# frontend formatting, type-check + builds (app and public website)
cd frontend && npm run format && npm run build && npm run build:site
```

**Formatting is done by the tools, not by hand**: Prettier for the frontend
(`frontend/.prettierrc.json`) and ruff for Python (`ruff.toml`), checked in CI. Run them
before committing, and turn off any other formatter your editor applies on save (or point
it to these two), so a pull request only changes the lines it means to. The commit that
reformatted everything is listed in `.git-blame-ignore-revs`: GitHub's blame skips it, and
`git config blame.ignoreRevsFile .git-blame-ignore-revs` makes your own `git blame` skip it too.

On Windows use `.venv\Scripts\python.exe`. After changing frontend dependencies on Windows
or macOS, refresh the lock file for Linux (CI and Docker run `npm ci` there; npm drops the
optional packages of other platforms):
`docker run --rm -v "$PWD/frontend:/web" -w /web node:22-slim npm install --package-lock-only`. The analysis app runs with `start.ps1` /
`start.sh`; the website pages (`/`, `/demo`, `/docs`) need no backend.

## Guidelines

The full code guidelines are in [docs/development.md](docs/development.md). In short:

- **Accuracy over heuristics**: prefer rules of the game and physics to per-video tuning.
  When you change detection or scoring, report the effect on test videos (rallies, score
  edits against the sheet) before and after.
- **The local app stays local**: it never uploads videos or analyses anywhere. The future
  hosted service ([ROADMAP.md](ROADMAP.md)) is a separate deployment users choose.
- **Bilingual UI**: every user-facing string goes in both `fr.ts` and `en.ts`.
- **Keep the badminton workflow working** when touching shared code.
- **Licences**: only dependencies and models whose licence allows commercial use and is
  compatible with the AGPL-3.0 (no "non-commercial" weights).
- Do not commit videos, analyses (`data/`), model weights or secrets.
- **Formatting**: `npm run format` (frontend) and `ruff format .` (Python) before committing.

## Code of conduct

Be kind and constructive: see [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
