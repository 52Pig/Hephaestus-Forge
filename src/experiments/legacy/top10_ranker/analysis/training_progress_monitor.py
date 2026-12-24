# recall/top10_exploration/analysis/training_progress_monitor.py
# coding=utf8
"""
监控训练进度的简单脚本

用法：
    python -m recall.top10_exploration.analysis.training_progress_monitor
"""
import os
import time

def monitor_training():
    checkpoint_dir = "checkpoints/mse_baseline_v12_extended"

    print("正在监控训练进度...")
    print(f"Checkpoint 目录: {checkpoint_dir}")
    print("=" * 60)

    last_count = 0
    while True:
        if os.path.exists(checkpoint_dir):
            files = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
            if len(files) != last_count:
                last_count = len(files)
                print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}]")
                print(f"已保存 {len(files)} 个 checkpoints:")
                for f in sorted(files):
                    size = os.path.getsize(os.path.join(checkpoint_dir, f)) / (1024*1024)
                    print(f"  - {f} ({size:.1f} MB)")

        time.sleep(30)  # 每30秒检查一次

if __name__ == "__main__":
    try:
        monitor_training()
    except KeyboardInterrupt:
        print("\n监控已停止")
