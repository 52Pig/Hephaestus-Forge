#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
直接启动v14训练的Python脚本
"""
import subprocess
import sys
import os
from pathlib import Path

os.chdir('D:/tool/pycharm_workspace/Hephaestus-Forge')

print("="*60)
print("Starting v14 Training Experiments")
print("="*60)
print()

# 训练脚本列表
scripts = [
    ('train_v14_margin_ranking_fixed.py', 'v14a_training.log', 'Margin Ranking Loss'),
    ('train_v14b_classification_simple.py', 'v14b_training.log', 'Classification'),
    ('train_v14c_large_model.py', 'v14c_training.log', 'Large Model')
]

started = []

for script, logfile, name in scripts:
    if Path(script).exists():
        print(f"[Starting] {name}...")
        print(f"  Script: {script}")
        print(f"  Log: {logfile}")

        try:
            # 启动后台进程
            with open(logfile, 'w', encoding='utf-8') as f:
                process = subprocess.Popen(
                    [sys.executable, script],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    cwd='D:/tool/pycharm_workspace/Hephaestus-Forge'
                )

            started.append({
                'name': name,
                'pid': process.pid,
                'log': logfile
            })

            print(f"  SUCCESS (PID: {process.pid})")
            print()

        except Exception as e:
            print(f"  FAILED: {e}")
            print()
    else:
        print(f"[Skipped] {name} - script not found: {script}")
        print()

print("="*60)
print(f"Successfully started {len(started)} training process(es)")
print("="*60)
print()

for info in started:
    print(f"  [{info['name']}]")
    print(f"    PID: {info['pid']}")
    print(f"    Log: {info['log']}")
    print()

print("Monitor progress:")
for info in started:
    print(f"  tail -f {info['log']}")

print()
print("Estimated completion: 2-6 hours")
