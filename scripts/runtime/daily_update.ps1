# Daily prediction update — run via Windows Task Scheduler after market close
# Finds the latest quant data date, runs inference if needed, merges with existing CSV.

param(
    [string]$DataDir = "D:\tool\dataset\quant_data",
    [string]$OutputCsv = "D:\tool\pycharm_workspace\Hephaestus-Forge\inference_results\all_predictions.csv",
    [string]$LogDir = "D:\tool\pycharm_workspace\Hephaestus-Forge\logs"
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
$PythonExe = "D:\tool\pyclient\python396\python.exe"
$GenerateScript = Join-Path $ScriptDir "generate_all_predictions.py"
$Today = Get-Date -Format "yyyyMMdd"
$LogFile = Join-Path $LogDir "daily_update_$Today.log"

# Ensure log dir exists
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir -Force | Out-Null }

function Write-Log($msg) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "$ts $msg" | Out-File -Append -Encoding utf8 $LogFile
    Write-Host "$ts $msg"
}

Write-Log "=== Daily prediction update started ==="
Write-Log "Task scheduled: 16:05 | Will wait up to 6h for today's data"

# Step 0: Wait for today's quant data to be available
# Data download (2_rt_download_hs_quant_base_from_qmt) runs ~19:11
# We check every 30min and wait up to 6 hours (until ~22:05)
$todayStr = Get-Date -Format "yyyyMMdd"
$todayFile = Join-Path $DataDir "hs_quant_base_$todayStr.json"
$maxWait = [datetime]::Now.AddHours(6)
$waited = $false

while (-not (Test-Path $todayFile) -and [datetime]::Now -lt $maxWait) {
    if (-not $waited) {
        Write-Log "Step 0: Today's data ($todayFile) not ready yet, waiting..."
        $waited = $true
    }
    Start-Sleep -Seconds 1800  # 30 min
    Write-Log "  Still waiting... ($(Get-Date -Format 'HH:mm'))"
}

if (Test-Path $todayFile) {
    if ($waited) { Write-Log "  Data ready at $(Get-Date -Format 'HH:mm:ss')" }
} else {
    Write-Log "  Timeout: today's data still not available, using latest available date"
}

# Step 1: Find latest quant data date
Write-Log "Step 1: Finding latest quant data date..."
$latestDate = $null
$latestDateStr = $null
Get-ChildItem -Path $DataDir -Filter "hs_quant_base_*.json" | ForEach-Object {
    if ($_.Name -match "hs_quant_base_(\d{8})\.json") {
        $d = $matches[1]
        if ($d -gt $latestDateStr) { $latestDateStr = $d }
    }
}

if (-not $latestDateStr) {
    Write-Log "ERROR: No quant data files found in $DataDir"
    exit 1
}
Write-Log "  Latest data date: $latestDateStr"

# Step 2: Check if predictions already exist for latest date
Write-Log "Step 2: Checking existing predictions..."
$needsUpdate = $true
if (Test-Path $OutputCsv) {
    $existing = Get-Content $OutputCsv -Tail 5 | Select-String $latestDateStr -Quiet
    if ($existing) {
        Write-Log "  Predictions for $latestDateStr already exist — skipping"
        $needsUpdate = $false
    }
}

if (-not $needsUpdate) {
    Write-Log "=== Already up to date, exiting ==="
    exit 0
}

# Step 3: Run inference for latest date only
Write-Log "Step 3: Running inference for $latestDateStr..."
$StartDate = [datetime]::ParseExact($latestDateStr, "yyyyMMdd", $null).AddDays(-1).ToString("yyyy-MM-dd")
$EndDate = [datetime]::ParseExact($latestDateStr, "yyyyMMdd", $null).ToString("yyyy-MM-dd")
$TempOutput = Join-Path $ScriptDir "temp_predictions_$latestDateStr.csv"

$GenArgs = @(
    "-u", $GenerateScript,
    "--data_dir", $DataDir,
    "--feature_dir", "D:\tool\dataset\feature_data",
    "--model_path", "D:\tool\pycharm_workspace\Hephaestus-Forge\checkpoints\best_predictor_model.pth",
    "--meta_file", "D:\tool\dataset\source_data\train_data_binary_cache\meta.pkl",
    "--config_file", "D:\tool\pycharm_workspace\Hephaestus-Forge\conf\config.ini",
    "--scaler_file", "D:\tool\pycharm_workspace\Hephaestus-Forge\feature_scalers.json",
    "--output", $TempOutput,
    "--start_date", $StartDate,
    "--end_date", $EndDate,
    "--seq_len", "20",
    "--device", "cuda"
)

Write-Log "  Running: $PythonExe $($GenArgs -join ' ')"
$proc = Start-Process -FilePath $PythonExe -ArgumentList $GenArgs -NoNewWindow -Wait -PassThru -RedirectStandardOutput "$LogDir\gen_stdout_$Today.log" -RedirectStandardError "$LogDir\gen_stderr_$Today.log"

if ($proc.ExitCode -ne 0) {
    Write-Log "ERROR: Inference failed with exit code $($proc.ExitCode)"
    Write-Log "  Check: $LogDir\gen_stderr_$Today.log"
    exit 1
}
Write-Log "  Inference completed successfully"

# Step 4: Merge with existing CSV
Write-Log "Step 4: Merging with existing predictions..."
$PythonMerge = @"
import pandas as pd, sys

old_path = r'$OutputCsv'
new_path = r'$TempOutput'

new = pd.read_csv(new_path)
print(f'New predictions: {len(new)} rows, {new.date.nunique()} dates')

if pd.io.common.file_exists(old_path):
    old = pd.read_csv(old_path)
    old_dates = set(old.date.unique())
    new_dates = set(new.date.unique())
    overlap = old_dates & new_dates
    if overlap:
        old = old[~old.date.isin(overlap)]
        print(f'Removed {len(old[old.date.isin(overlap)])} overlapping rows for dates: {overlap}')
    combined = pd.concat([old, new], ignore_index=True)
    combined = combined.sort_values(['date', 'stock_code'])
    print(f'Combined: {len(combined)} rows, {combined.date.nunique()} dates ({combined.date.min()} to {combined.date.max()})')
else:
    combined = new
    print(f'New file: {len(combined)} rows')

combined.to_csv(old_path, index=False, encoding='utf-8-sig')
print(f'Saved to {old_path}')
"@

$MergeResult = & $PythonExe -c $PythonMerge 2>&1
$MergeResult | ForEach-Object { Write-Log "  $_" }

if ($LASTEXITCODE -ne 0) {
    Write-Log "ERROR: Merge failed"
    exit 1
}

# Step 5: Cleanup temp file
Remove-Item $TempOutput -Force -ErrorAction SilentlyContinue

# Step 6: Deploy to backup location (atropos)
Write-Log "Step 5: Deploying to atropos..."
$AtroposPath = "D:\software\atropos\all_predictions.csv"
$BackupPath = "D:\software\atropos\all_predictions_$latestDateStr.csv"
if (Test-Path $AtroposPath) {
    Copy-Item $AtroposPath $BackupPath -Force
    Write-Log "  Backed up to $BackupPath"
}
Copy-Item $OutputCsv $AtroposPath -Force
Write-Log "  Deployed to $AtroposPath"

Write-Log "=== Daily update completed successfully ==="
