@echo off
cd /d D:\software
set DT=%date:~0,4%%date:~5,2%%date:~8,2%
python -u atropos\build_dragon_pool_fast.py >> D:\tool\pycharm_workspace\Hephaestus-Forge\logs\pool_update_%DT%.log 2>&1
