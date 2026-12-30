# Development guidelines

How code is written in NitoMatch. [CONTRIBUTING.md](../CONTRIBUTING.md) says how a change
gets in; this page says what a good change looks like. When a rule here gets in your way
for a good reason, say so in the pull request.

## Principles

1. **Accuracy is measured, not felt.** Detection, shot or score changes come with numbers
   on test videos, before and after (rallies found, shots right against a labelled sheet,
   score edits needed). A change that fixes one video and breaks another is not a fix.
2. **Rules of the game and physics before per-video tuning.** A threshold that only makes
   sense for one camera or one hall is a smell; a rule of badminton or a physical model
   (gravity, drag) generalises.
3. **The local app never sends anything anywhere.** No telemetry, no upload, no call to a
   third-party service from the analysis app. The hosted service (see
   [ROADMAP.md](../ROADMAP.md)) is a separate deployment that users choose.
4. **English in the repository, bilingual in the app.** Code, identifiers, comments,
   commit messages and documentation are in English. Every user-facing text exists in
   French and English (`frontend/src/i18n/`, `backend/nitobad/i18n.py`, `knowledge/`; what only
   the football server can say: `tr("English", "Français")`, `sports/football/i18n.py`).
   A text drawn on a video (a HUD, a top view, a label burnt into a clip) is in the language
   chosen *for that video*, never in the interface's: a French user may make a video for
   English speakers. Whatever writes a video takes that language as a setting (`hud.lang` for
   badminton, `video_lang` for football) and the screen that launches it offers the choice,
   the interface's language being only its default.
5. **Small, readable steps.** A pull request does one thing. Refactors and behaviour
   changes go in separate pull requests.

## Repository layout

```
backend/nitobad/                    badminton engine + FastAPI app (to become nitomatch/{core,sports/<id>}, docs/architecture.md)
backend/nitomatch/sports/football/  football engine, application (app.py) and routes (api.py)
backend/nitomatch/exchange.py       match bundles, shared by every sport
backend/tests/                      tests that run without models or GPU (football: tests/football)
knowledge/                          coaching rules and texts (YAML, FR/EN)
schema/                             JSON schemas of match.json, one per sport
frontend/src/                       Vue 3 app + public website (landing, demo, docs)
frontend/src/football/              the football screens; their texts in src/i18n/football.{fr,en}.ts
scripts/                            PyTorch and model download, commit message check
docs/                               install, architecture, engine notes, match format, these guidelines
```

## Python (backend)

- Python 3.12. Type hints on public functions and dataclass fields.
- **Units in names or comments**: metres, seconds, frames, km/h, pixels. Store time as
  frame indices inside the engine; convert with `fps` at the edges (JSON, UI).
- **Coordinates**: court metres with `x` across (0..6.1), `y` along (0..13.4, net at 6.7),
  `z` up; image pixels `(u, v)`. Say which one a variable holds. Football: pitch metres with
  `x` along the length from the left goal of the plan, `y` across from the top touchline.
- **`match.json` is a public contract**: a change goes through `schema/` and
  `docs/match-format.md`; a minor version only adds fields, and `null` means "not computed".
- NumPy: vectorise loops over frames; keep `NaN` for "not seen" rather than magic values.
- Docstrings and comments explain **why** (the badminton or physics reason, the bug it
  prevents), not what the next line does.
- No global state; settings travel in dataclasses (`JobSettings`, `HudOptions`...).
- **Never name a graphics card maker in the engine.** The compute device comes from
  `device.current()` and the video encoder from `encoders.pick()`: code that calls
  `torch.cuda` directly only works on some of the supported cards.
- Formatting and lint: `ruff format .` then `ruff check .` from the repository root
  (config in `ruff.toml`, ruff 0.17.x); CI checks both.
- Tests: `pytest` in `backend/tests` for logic that runs without a GPU (geometry, scoring,
  classification rules, parsing). Build small synthetic inputs rather than shipping
  videos.

## TypeScript and Vue (frontend)

- Vue 3 `<script setup lang="ts">`, Composition API, TypeScript strict: `vue-tsc` must
  pass (`npm run build`).
- Formatting: Prettier (`frontend/.prettierrc.json`, the version pinned in
  `package.json`): `npm run format` in `frontend`; CI runs `npm run format:check`.
- Pure logic (geometry, maths, data shaping) lives in `src/lib/`, not in components, so it
  can be reused and tested.
- Texts go through vue-i18n: add the key to **both** `src/i18n/fr.ts` and `en.ts`.
- No new UI framework or CSS library without discussing it first; reuse the existing
  variables (`--accent`, `--panel`...).
- Keep the public website build working (`npm run build:site`): it has no backend.
- Controls must not move under the cursor when clicked (reserve the space of buttons that
  appear later, keep panel sizes stable between steps).

## Dependencies, models and licences

NitoMatch is AGPL-3.0 and will also run as a paid hosted service. Before adding a
dependency, a model or its weights, check its licence:

- **OK**: MIT, BSD, Apache-2.0, ISC, MPL-2.0, LGPL, GPL-3.0, AGPL-3.0.
- **Not OK**: "non-commercial" or "research only" licences (CC BY-NC, many academic
  model weights), GPL-2.0-*only* code, anything without a licence.
- Record every new component in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
- Model weights are downloaded (`scripts/download_models.py`), never committed.

## Data and privacy

- Never commit videos, frames or analyses of real people (`data/` is ignored). Test
  assets are synthetic, or filmed with everyone's consent and shared on purpose.
- Logs and error messages must not contain file paths outside the data folder or any
  personal data.

## Git

- Branches: `fix/short-name`, `feat/short-name`, `docs/...`, `chore/...`.
- Commit and pull request titles follow Conventional Commits, as Commitizen writes them:
  `type(scope): description`, imperative, short, in English (*"fix(app): keep setup
  buttons in place"*); the body says why. Types and scopes are listed in
  [CONTRIBUTING.md](../CONTRIBUTING.md). Pull requests are squash-merged: the title
  becomes the commit on `main`, and CI refuses a title that does not follow the format.
- Commits are signed off (`git commit -s`): the `Signed-off-by` line certifies that you
  may submit the change under the project's licence ([CONTRIBUTING.md](../CONTRIBUTING.md)).
- Do not rewrite a branch someone else works on; never force-push `main`.

## Releases

Versions follow [Semantic Versioning](https://semver.org/). A release is a tag and a GitHub
release, made by a maintainer in two steps:

1. A pull request titled `chore(release): X.Y.Z` runs `python scripts/build_changelog.py`,
   which gathers the entries of `changelog.d/`, then gives the "Unreleased" section of
   [CHANGELOG.md](../CHANGELOG.md) its version and its date, opens a new empty "Unreleased"
   section above it, and sets the version in `frontend/package.json` and in
   `backend/nitobad/api.py`.
2. Once it is merged, the tag `vX.Y.Z` is put on that commit and a GitHub release is
   published with that section of the changelog as its notes (marked as a pre-release for a
   beta).

Between two releases, a pull request that changes what users see adds a file to
[changelog.d/](../changelog.d/README.md) and leaves CHANGELOG.md alone, so that pull
requests do not conflict with one another.

## Checks before opening a pull request

```bash
ruff format . && ruff check .                  # Python formatting and lint (repository root)
cd backend && python -m pytest -q tests        # backend tests
cd frontend && npm run format && npm run build && npm run build:site
```

For engine changes, also run the analysis on at least one real video and look at the HUD
video and the result tabs.
