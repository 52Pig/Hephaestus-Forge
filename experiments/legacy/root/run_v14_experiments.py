#!/usr/bin/env python3
"""
v14统一训练启动器 - 并行测试多个方向

测试方向：
1. Margin Ranking Loss
2. Classification (4-class)
3. Huber Loss (robust MSE)

每个方向训练3 epochs快速验证，选最优的继续完整训练
"""
import subprocess
import time
import sys

EXPERIMENTS = [
    {
        'name': 'v14a_margin_ranking',
        'script': 'train_v14_margin_ranking_fixed.py',
        'description': 'Pairwise margin ranking loss'
    },
    {
        'name': 'v14b_classification',
        'script': 'train_v14b_classification_simple.py',
        'description': '4-class classification ranking'
    },
]

def run_experiment(exp):
    """运行一个实验"""
    print("\n" + "=" * 70)
    print(f"Starting: {exp['name']}")
    print(f"Description: {exp['description']}")
    print("=" * 70)

    log_file = f"{exp['name']}_training.log"

    try:
        result = subprocess.run(
            [sys.executable, exp['script']],
            capture_output=True,
            text=True,
            timeout=3600  # 1小时超时
        )

        # 保存日志
        with open(log_file, 'w', encoding='utf-8') as f:
            f.write(result.stdout)
            if result.stderr:
                f.write("\n=== STDERR ===\n")
                f.write(result.stderr)

        print(f"\nCompleted: {exp['name']}")
        print(f"Log saved to: {log_file}")

        # 提取最终结果
        lines = result.stdout.split('\n')
        for line in lines[-20:]:
            if 'Best' in line or 'Spearman' in line:
                print(f"  {line.strip()}")

        return True

    except subprocess.TimeoutExpired:
        print(f"\nTimeout: {exp['name']} (1 hour limit)")
        return False
    except Exception as e:
        print(f"\nError: {exp['name']}: {e}")
        return False

if __name__ == "__main__":
    print("=" * 70)
    print("v14 Multi-Experiment Runner")
    print("=" * 70)
    print(f"\nTotal experiments: {len(EXPERIMENTS)}")
    print(f"Estimated time: {len(EXPERIMENTS)} hours")

    start_time = time.time()
    results = {}

    for i, exp in enumerate(EXPERIMENTS, 1):
        print(f"\n\n[{i}/{len(EXPERIMENTS)}] Running: {exp['name']}")
        success = run_experiment(exp)
        results[exp['name']] = success

    elapsed = time.time() - start_time

    print("\n\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(f"\nTotal time: {elapsed/3600:.1f} hours")
    print("\nResults:")
    for name, success in results.items():
        status = "✓ Completed" if success else "✗ Failed"
        print(f"  {status}: {name}")

    print("\n\nCheck individual log files for detailed results:")
    for exp in EXPERIMENTS:
        print(f"  - {exp['name']}_training.log")

    print("\n" + "=" * 70)
