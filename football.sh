#!/usr/bin/env bash
# The football engine from the command line, one step at a time.
#
#   ./football.sh doctor                       what this computer can do
#   ./football.sh -h                           every step, and a first test on a clip
#   ./football.sh adopt ~/nitofoot my-match    a match of a NitoFoot folder brought into NitoMatch
#
# Run ./setup.sh once before. See docs/football.md.
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
py="$root/backend/.venv/bin/python"
[ -x "$py" ] || { echo "NitoMatch is not installed yet: run ./setup.sh first." >&2; exit 1; }
# the engine is found through PYTHONPATH so that the paths you type stay relative to the
# folder you are in
PYTHONPATH="$root/backend" exec "$py" -m nitomatch.sports.football "$@"
