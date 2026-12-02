$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $env:USERPROFILE 'anaconda3/envs/nlp/python.exe'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = "$(Join-Path $root 'data/.deps');$env:PYTHONPATH"
if ($args.Count -lt 1) { throw 'Use tests, replay, report, approve, click or video.' }
$command = $args[0]
if ($command -eq 'video') {
    $rest = $args | Select-Object -Skip 1
    & $py (Join-Path $PSScriptRoot 'check_stage05_video.py') @rest
} elseif ($command -eq 'click') {
    $rest = $args | Select-Object -Skip 1
    & $py (Join-Path $PSScriptRoot 'check_click_diagnostics.py') @rest
} else {
    & $py (Join-Path $PSScriptRoot 'verify_stage05.py') @args
}
exit $LASTEXITCODE
