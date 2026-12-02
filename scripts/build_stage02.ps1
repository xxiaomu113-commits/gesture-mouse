$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    Write-Output 'PS> python scripts/import_hgr_stage02.py'
    python scripts/import_hgr_stage02.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Output 'PS> python scripts/audit_public_stage02.py'
    python scripts/audit_public_stage02.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Output 'PS> python scripts/stage02_data.py all'
    python scripts/stage02_data.py all
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
