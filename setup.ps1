# One-time install on Windows: Python environment with the PyTorch build of your graphics
# card, backend dependencies, shuttle-tracking weights and the interface.
#
#   .\setup.ps1                  look at the graphics card and choose the PyTorch build
#   .\setup.ps1 -Torch cpu       or choose: cuda (NVIDIA), rocm (AMD, Linux only), xpu (Intel Arc), cpu, skip
#   .\setup.ps1 -Detector rfdetr the detector family: yolo (Ultralytics, AGPL-3.0, the default) or
#                                rfdetr (RF-DETR, Apache-2.0); only that one is installed
#   .\setup.ps1 -DataDir E:\NitoMatch   where the videos sent and the analyses go (data\ here by
#                                default); it can be changed later on the Storage page of the app
#
# "skip" leaves PyTorch alone, for a build you installed yourself (AMD cards on Windows:
# see docs/install.md). ROCm on the PyTorch index is Linux only: on Windows, install AMD's
# own build by hand, then run the setup again with -Torch skip.
param(
    [ValidateSet("auto", "cuda", "rocm", "xpu", "cpu", "skip")][string]$Torch = "auto",
    [ValidateSet("yolo", "rfdetr")][string]$Detector = "yolo",
    [string]$DataDir = ""
)

$root = Split-Path -Parent $MyInvocation.MyCommand.Path

function Need($cmd, $hint) {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) {
        Write-Host "Missing: $cmd. $hint" -ForegroundColor Red
        exit 1
    }
}
function Check($what) {
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Setup stopped: $what failed (see the messages above)." -ForegroundColor Red
        exit 1
    }
}
Need python "Install Python 3.12 (winget install Python.Python.3.12) and reopen PowerShell."
Need npm "Install Node 20+ (winget install OpenJS.NodeJS.LTS) and reopen PowerShell."
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Python 3.11 or newer is needed (3.12 recommended): winget install Python.Python.3.12" -ForegroundColor Red
    exit 1
}
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host "Warning: ffmpeg not found (winget install Gyan.FFmpeg). It is needed to render the HUD video." -ForegroundColor Yellow
}

# a relative folder starts from where the script is called; "/" so that a final "\" does not escape a quote
if ($DataDir) { $DataDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($DataDir) -replace "\\", "/" }
Set-Location "$root\backend"
if (-not (Test-Path ".venv")) { python -m venv .venv; Check "creating the Python environment" }
$py = "$root\backend\.venv\Scripts\python.exe"
if ($DataDir) { & $py -m nitobad.data_folder $DataDir; Check "choosing the data folder" }
& $py -m pip install --upgrade pip
& $py "$root\scripts\install_torch.py" --variant $Torch; Check "installing PyTorch"
& $py -m pip install -r "requirements-$Detector.txt"; Check "installing the backend dependencies"

# TrackNetV3 checkpoints (shuttle tracking) -> backend/models/tracknetv3/
& $py "$root\scripts\download_models.py" --optional

Set-Location "$root\frontend"
npm ci --no-audit --no-fund; Check "installing the interface"
Set-Location "$root\backend"
& $py -c "from nitobad import device; d = device.current(); print('Analysis will run on:', d.name if d.accelerated else 'the CPU (no usable graphics card found: slower)')"
& $py -m nitobad.data_folder
Set-Location $root
Write-Host "OK. Start NitoMatch with .\start.ps1, or analyse a video from the command line with .\analyse.ps1" -ForegroundColor Green
