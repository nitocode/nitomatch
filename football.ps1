# The football engine from the command line, one step at a time.
#
#   .\football.ps1 doctor                       what this computer can do
#   .\football.ps1 -h                           every step, and a first test on a clip
#   .\football.ps1 adopt C:\nitofoot my-match   a match of a NitoFoot folder brought into NitoMatch
#
# Run .\setup.ps1 once before. See docs/football.md.
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = "$root\backend\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "NitoMatch is not installed yet: run .\setup.ps1 first." -ForegroundColor Red
    exit 1
}
# the engine is found through PYTHONPATH so that the paths you type stay relative to the
# folder you are in
$env:PYTHONPATH = "$root\backend"
& $py -m nitomatch.sports.football @args
exit $LASTEXITCODE
