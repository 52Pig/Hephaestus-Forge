#!/usr/bin/env python3
"""
启动v14训练的Python启动器
"""
import subprocess
import sys
import os

os.chdir('D:/tool/pycharm_workspace/Hephaestus-Forge')

print("Starting v14a margin ranking training...")

# 启动训练进程
process = subprocess.Popen(
    [sys.executable, 'train_v14_margin_ranking_fixed.py'],
    stdout=open('v14a_training.log', 'w'),
    stderr=subprocess.STDOUT,
    cwd='D:/tool/pycharm_workspace/Hephaestus-Forge'
)

print(f"Training started! PID: {process.pid}")
print(f"Log: v14a_training.log")
print(f"\nMonitor progress:")
print(f"  tail -f v14a_training.log")
