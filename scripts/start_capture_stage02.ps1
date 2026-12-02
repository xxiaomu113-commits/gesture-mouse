$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$localDeps = Join-Path $root 'data/.deps'
$stage01Deps = Join-Path $env:TEMP 'stage01_camera_deps'
$env:PYTHONPATH = "$localDeps;$stage01Deps;$env:PYTHONPATH"
python (Join-Path $PSScriptRoot 'capture_stage02.py') @args
exit $LASTEXITCODE
