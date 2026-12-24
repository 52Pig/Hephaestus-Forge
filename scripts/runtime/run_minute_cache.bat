@echo off
cd /d D:\software
set DT=%date:~0,4%%date:~5,2%%date:~8,2%
python -u atropos\precompute_minute_embs.py >> D:\tool\pycharm_workspace\Hephaestus-Forge\logs\minute_cache_%DT%.log 2>&1
