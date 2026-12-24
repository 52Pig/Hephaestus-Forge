# v14训练启动脚本
# 使用方法：在PowerShell中运行此脚本

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "启动v14训练实验" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

Set-Location "D:\tool\pycharm_workspace\Hephaestus-Forge"

Write-Host "[1/3] 启动 v14a: Margin Ranking Loss..." -ForegroundColor Yellow
Start-Process python -ArgumentList "train_v14_margin_ranking_fixed.py" -RedirectStandardOutput "v14a_training.log" -RedirectStandardError "v14a_training_err.log" -NoNewWindow
Write-Host "  启动成功，日志: v14a_training.log" -ForegroundColor Green
Start-Sleep -Seconds 5

Write-Host ""
Write-Host "[2/3] 启动 v14b: Classification..." -ForegroundColor Yellow
Start-Process python -ArgumentList "train_v14b_classification_simple.py" -RedirectStandardOutput "v14b_training.log" -RedirectStandardError "v14b_training_err.log" -NoNewWindow
Write-Host "  启动成功，日志: v14b_training.log" -ForegroundColor Green
Start-Sleep -Seconds 5

Write-Host ""
Write-Host "[3/3] 启动 v14c: Large Model..." -ForegroundColor Yellow
Start-Process python -ArgumentList "train_v14c_large_model.py" -RedirectStandardOutput "v14c_training.log" -RedirectStandardError "v14c_training_err.log" -NoNewWindow
Write-Host "  启动成功，日志: v14c_training.log" -ForegroundColor Green

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "所有训练已在后台启动！" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "查看进度：" -ForegroundColor Yellow
Write-Host "  Get-Content v14a_training.log -Tail 50 -Wait" -ForegroundColor White
Write-Host "  Get-Content v14b_training.log -Tail 50 -Wait" -ForegroundColor White
Write-Host "  Get-Content v14c_training.log -Tail 50 -Wait" -ForegroundColor White
Write-Host ""
Write-Host "预计完成时间：2-6小时" -ForegroundColor Yellow
