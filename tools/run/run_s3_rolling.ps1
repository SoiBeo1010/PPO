$ErrorActionPreference = 'Stop'
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '../..'))
$python = Join-Path (Get-Location) '.venv/Scripts/python.exe'
$log = Join-Path (Get-Location) ("results/step2_scenario_bank/v9_S3_rolling_{0}.log" -f (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
$env:PYTHONPATH = '.'
& $python -u tools/run/verify_package.py | Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
# Windows PowerShell surfaces redirected native stderr as error records.
# Continue through them so the traceback and exit code are both recorded.
$ErrorActionPreference = 'Continue'
& $python -u tools/baseline/run_rolling_all.py --workers 6 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object -FilePath $log -Append
$status = $LASTEXITCODE
"S3_ROLLING_EXIT_CODE=$status" | Tee-Object -FilePath $log -Append
exit $status
