#!/usr/bin/env bash
# One-time install on Linux / macOS: Python environment with the PyTorch build of your
# graphics card, backend dependencies, shuttle-tracking weights and the interface.
#
#   ./setup.sh                 look at the graphics card and choose the PyTorch build
#   ./setup.sh --torch=cpu     or choose: cuda (NVIDIA), rocm (AMD), xpu (Intel Arc), mps, cpu, skip
#   ./setup.sh --detector=rfdetr   the detector family: yolo (Ultralytics, AGPL-3.0, the default) or
#                              rfdetr (RF-DETR, Apache-2.0); only that one is installed
#   ./setup.sh --data-dir=/mnt/videos/nitomatch   where the videos sent and the analyses go (data/
#                              here by default); it can be changed later on the Storage page of the app
#
# "skip" leaves PyTorch alone, for a build you installed yourself.
set -euo pipefail
FROM="$PWD"
cd "$(dirname "$0")"

TORCH=auto
DETECTOR=yolo
DATA=
for arg in "$@"; do
  case "$arg" in
    --torch=*) TORCH="${arg#--torch=}" ;;
    --detector=*) DETECTOR="${arg#--detector=}" ;;
    --data-dir=*) DATA="${arg#--data-dir=}" ;;
    *) echo "Unknown option: $arg (expected --torch=<variant>, --detector=<family> or --data-dir=<folder>)" >&2; exit 2 ;;
  esac
done
# a relative folder starts from where the script is called
case "$DATA" in
  ""|/*|"~"*) ;;
  *) DATA="$FROM/$DATA" ;;
esac
case "$DETECTOR" in
  yolo|rfdetr) ;;
  *) echo "Unknown detector family '$DETECTOR' (expected: yolo, rfdetr)" >&2; exit 2 ;;
esac
case "$TORCH" in
  auto|cuda|rocm|xpu|mps|cpu|skip) ;;
  *) echo "Unknown PyTorch variant '$TORCH' (expected: auto, cuda, rocm, xpu, mps, cpu, skip)" >&2; exit 2 ;;
esac

need() { command -v "$1" >/dev/null 2>&1 || { echo "Missing: $1. $2" >&2; exit 1; }; }
PY=${PYTHON:-}
if [ -z "$PY" ]; then
  for c in python3.12 python3 python; do command -v "$c" >/dev/null 2>&1 && { PY=$c; break; }; done
fi
[ -n "$PY" ] || { echo "Missing: Python 3.12" >&2; exit 1; }
"$PY" -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" \
  || { echo "Python 3.11 or newer is needed (3.12 recommended); found: $("$PY" --version)" >&2; exit 1; }
need npm "Install Node 20+ (https://nodejs.org or nvm)."
command -v ffmpeg >/dev/null 2>&1 || echo "Warning: ffmpeg not found. It is needed to render the HUD video." >&2

[ -d backend/.venv ] || "$PY" -m venv backend/.venv
VPY=backend/.venv/bin/python
if [ -n "$DATA" ]; then (cd backend && .venv/bin/python -m nitobad.data_folder "$DATA"); fi
"$VPY" -m pip install --upgrade pip
"$VPY" scripts/install_torch.py --variant "$TORCH"
"$VPY" -m pip install -r "backend/requirements-$DETECTOR.txt"
"$VPY" scripts/download_models.py --optional

(cd frontend && npm ci --no-audit --no-fund)
(cd backend && .venv/bin/python -c "from nitobad import device; d = device.current(); print('Analysis will run on:', d.name if d.accelerated else 'the CPU (no usable graphics card found: slower)')")
(cd backend && .venv/bin/python -m nitobad.data_folder)
echo "OK. Start NitoMatch with ./start.sh, or analyse a video from the command line with ./analyse.sh"
