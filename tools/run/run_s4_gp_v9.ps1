$ErrorActionPreference = 'Stop'
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '../..'))
$python = Join-Path (Get-Location) '.venv/Scripts/python.exe'
$env:PYTHONPATH = '.'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$logDir = 'audit/run_logs'
$data = 'data_processed/gp_spot_v9'
$models = 'models/gp_spot'
$candidate = "$models/gp_spot_tau_v9.joblib"
$old = "$models/gp_spot_tau_v8_I0.joblib"
$report = 'results/step5_gp_spot/v9_gp_train_report.md'
$fitOk = "$data/fit.ok"
$initialProgress = Get-Content -LiteralPath 'results/v9_progress.md'
if (-not ($initialProgress | Where-Object { $_ -match '^\| S3 \(P3\) \| XONG \|' })) {
    throw 'S3 has not passed. Complete it before starting S4.'
}
New-Item -ItemType Directory -Force -Path $logDir,$data | Out-Null
$log = Join-Path $logDir "v9_S4_GP_${stamp}.log"

function Run-Step([string]$stage, [string[]]$pythonArgs) {
    "[S4] $stage" | Tee-Object -FilePath $log -Append | Out-Host
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $python -u @pythonArgs 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object -FilePath $log -Append | Out-Host
    $code = $LASTEXITCODE
    $ErrorActionPreference = $previous
    "[S4] $stage exit=$code" | Tee-Object -FilePath $log -Append | Out-Host
    if ($code -ne 0) { throw "$stage failed with exit code $code. See $log" }
}

try {
    foreach ($pair in @(
        @("$models/gp_spot_tau.joblib", $old),
        @('data_processed/gp_spot/gp_spot_train.csv','data_processed/gp_spot/gp_spot_train_v8_I0.csv'),
        @('data_processed/gp_spot/gp_spot_val.csv','data_processed/gp_spot/gp_spot_val_v8_I0.csv')
    )) {
        if (-not (Test-Path -LiteralPath $pair[1])) { Copy-Item -LiteralPath $pair[0] -Destination $pair[1] }
    }
    foreach ($split in 'train','val') {
        $rows = if ($split -eq 'train') { 1500 } else { 2000 }
        $out = "$data/gp_spot_$split.csv"
        $pool = "$data/_pool_spot_$split.csv"
        $meta = "$data/collect_meta_$split.json"
        if ((Test-Path -LiteralPath $out) -and (Test-Path -LiteralPath $pool) -and (Test-Path -LiteralPath $meta)) {
            $record = Get-Content -Raw -LiteralPath $meta | ConvertFrom-Json
            if ($record.n_sampled -ne $rows -or $record.n_pool -ne 15000) { throw "Invalid saved GP $split collection." }
            "[S4] Reusing $split ($rows samples)" | Tee-Object -FilePath $log -Append
        } else {
            foreach ($artifact in $out,$pool,$meta) {
                if (Test-Path -LiteralPath $artifact) {
                    Move-Item -LiteralPath $artifact -Destination "$artifact.incomplete.$stamp"
                }
            }
            Run-Step "Collect $split" @('tools/gp_spot/collect_gp_spot_data.py','--v9','--split',$split,'--n-rows',"$rows",'--pool-rows','15000','--max-weeks','160','--out',$out)
        }
    }
    if (-not (Test-Path -LiteralPath $fitOk)) {
        if ((Test-Path -LiteralPath $candidate) -and (Test-Path -LiteralPath $report)) {
            Run-Step 'Recheck saved GP' @('-m','tools.gp_spot.recheck_saved_gp')
        } elseif ((Test-Path -LiteralPath $candidate) -or (Test-Path -LiteralPath $report)) {
            throw "Incomplete candidate/report pair. See $report."
        } else {
            Run-Step 'Fit and evaluate GP' @('tools/gp_spot/train_gp_spot.py','--v9','--train',"$data/gp_spot_train.csv",'--val',"$data/gp_spot_val.csv",'--out',$candidate,'--report',$report,'--compare-model',$old)
        }
        New-Item -ItemType File -Path $fitOk | Out-Null
    }
    Run-Step 'P08B with candidate' @('-m','tools.gp_spot.test_candidate_gp',$candidate,'--basetemp',"results/_pytest_s4_$stamp")
    'S4_GP_EXIT_CODE=0' | Tee-Object -FilePath $log -Append
} catch {
    "S4_GP_EXIT_CODE=1 $($_.Exception.Message)" | Tee-Object -FilePath $log -Append
    exit 1
}
