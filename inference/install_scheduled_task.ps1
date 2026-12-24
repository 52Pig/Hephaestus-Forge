# 右键 -> 以管理员身份运行 此脚本
# 会在任务计划程序 GUI 中创建可见的每日预测更新任务

$taskName = "Hephaestus-Daily-Prediction-Update"
$scriptPath = "D:\tool\pycharm_workspace\Hephaestus-Forge\inference\daily_update.ps1"

# Delete old
schtasks /delete /tn $taskName /f 2>$null
Unregister-ScheduledTask -TaskName $taskName -Confirm:$false -ErrorAction SilentlyContinue

$action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$scriptPath`""

$trigger = New-ScheduledTaskTrigger -Daily -At "16:05"

$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Hours 3) `
    -MultipleInstances IgnoreNew

Register-ScheduledTask `
    -TaskName $taskName `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Description "每日16:05自动运行 Hephaestus-Forge 推理，更新预测并部署到实盘" `
    -Force

Write-Host ""
Write-Host "Done! Open taskschd.msc -> F5 -> look for '$taskName'"
Get-ScheduledTask -TaskName $taskName | Format-List TaskName, State, NextRunTime
pause
