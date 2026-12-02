$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$nlp = Join-Path $env:USERPROFILE 'anaconda3/envs/nlp/python.exe'
$deps = Join-Path $root 'data/.deps'
$tempDeps = Join-Path $env:LOCALAPPDATA 'Temp/stage01_camera_deps'
$env:PYTHONPATH = "$deps;$tempDeps;$env:PYTHONPATH"
$env:PYTHONUTF8 = '1'
& $nlp (Join-Path $PSScriptRoot 'live_gesture.py') @args
exit $LASTEXITCODE
