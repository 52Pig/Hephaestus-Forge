@echo off
set PYTHONPATH=D:\tool\pycharm_workspace\Hephaestus-Forge;D:\software
powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "D:\tool\pycharm_workspace\Hephaestus-Forge\inference\daily_update.ps1"
