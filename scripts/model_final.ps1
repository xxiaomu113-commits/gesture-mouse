$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $env:USERPROFILE 'anaconda3/envs/nlp/python.exe'
$env:PYTHONPATH = "$(Join-Path $root 'data/.deps');$env:PYTHONPATH"
$env:PYTHONUTF8 = '1'
Push-Location $root
try {
    & $py (Join-Path $PSScriptRoot 'model_final.py') @args
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
