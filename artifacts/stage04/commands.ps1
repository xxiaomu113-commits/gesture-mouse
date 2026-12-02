param([switch]$Train)

$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$py = Join-Path $env:USERPROFILE 'anaconda3/envs/nlp/python.exe'

function Invoke-Stage([string]$Script, [string[]]$Arguments) {
    & $py $Script @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed: $Script $Arguments (exit $LASTEXITCODE)" }
}

Push-Location (Join-Path $PSScriptRoot '../..')
try {
    Invoke-Stage 'scripts/freeze_stage04.py'
    if ($Train) {
        if (Test-Path 'artifacts/stage04/evaluation_lock.json') {
            throw 'This directory contains a locked completed experiment. Use a fresh workspace copy for retraining.'
        }
        Invoke-Stage 'scripts/train_stage04.py' @('baseline')
        Invoke-Stage 'scripts/train_stage04.py' @('reject')
    }
    if (-not (Test-Path 'artifacts/stage04/evaluation_lock.json')) {
        Invoke-Stage 'scripts/eval_stage04.py' @('lock')
    }
    Invoke-Stage 'scripts/eval_stage04.py' @('val')
    Invoke-Stage 'scripts/eval_stage04.py' @('test')
    Invoke-Stage 'scripts/report_stage04.py'
}
finally {
    Pop-Location
}
