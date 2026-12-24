# run_dates.ps1
# Usage: .\run_dates.ps1

# Option A: Hard-coded list of dates (uncomment if needed)
# $dates = @("20241227", "20241228", "20241229")

# Option B: Read dates from dates.txt (uncomment if needed)
# $dates = Get-Content -Path "dates.txt"

# Option C: Generate all dates in a range (currently active)
$startDate = [datetime]"2025-01-02"
$endDate = [datetime]"2026-02-13"
$dates = @()
for ($date = $startDate; $date -le $endDate; $date = $date.AddDays(1)) {
    $dates += $date.ToString("yyyyMMdd")
}

foreach ($date in $dates) {
    Write-Host "Processing date: $date"
    python "2.online_get_train_feature_json.py" --date $date

    # Optional: check if the command succeeded
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Date $date failed, continuing with next" -ForegroundColor Red
    } else {
        Write-Host "Date $date completed" -ForegroundColor Green
    }
}