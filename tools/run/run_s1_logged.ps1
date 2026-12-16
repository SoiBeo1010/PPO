$ErrorActionPreference = 'Stop'
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '../..'))
$python = Join-Path (Get-Location) '.venv/Scripts/python.exe'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$log = Join-Path (Get-Location) "results/step2_scenario_bank/v9_S1_$stamp.log"
$env:PYTHONPATH = '.'
Start-Transcript -Path $log -NoClobber
try {
    & $python -u tools/run/verify_package.py
    if ($LASTEXITCODE -ne 0) { throw "verify_package failed: $LASTEXITCODE" }
    & $python -u tools/run/run_s1_pilot_continue.py --workers 4
    $runExit = $LASTEXITCODE
    Write-Host "S1_EXIT_CODE=$runExit"
    if ($runExit -ne 0) { throw "S1 failed: $runExit; see $log" }
    Write-Host "S1 finished; inspect v9_S1_pilot_continue.json before S2."
} finally {
    Stop-Transcript
}
