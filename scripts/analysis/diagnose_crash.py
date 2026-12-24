"""
诊断训练崩溃的脚本
检查可能导致系统重启的原因
"""
import torch
import psutil
import os
import sys

def check_memory():
    """检查系统内存"""
    mem = psutil.virtual_memory()
    print("=" * 50)
    print("系统内存状态:")
    print(f"  总内存: {mem.total / 1024**3:.1f} GB")
    print(f"  可用内存: {mem.available / 1024**3:.1f} GB")
    print(f"  使用率: {mem.percent}%")

    if mem.available < 8 * 1024**3:  # 少于8GB可用
        print("  ⚠️  警告: 可用内存不足8GB")
        return False
    return True

def check_gpu():
    """检查GPU状态"""
    print("=" * 50)
    print("GPU状态:")
    if not torch.cuda.is_available():
        print("  ❌ CUDA不可用")
        return False

    props = torch.cuda.get_device_properties(0)
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  显存总量: {props.total_memory / 1024**3:.1f} GB")
    print(f"  当前显存使用: {torch.cuda.memory_allocated(0) / 1024**3:.3f} GB")
    print(f"  CUDA版本: {torch.version.cuda}")
    print(f"  PyTorch版本: {torch.__version__}")
    return True

def estimate_training_memory():
    """估算训练所需内存"""
    print("=" * 50)
    print("训练内存估算:")

    # 假设的模型参数量
    model_params = 10_000_000  # 约10M参数
    param_size = model_params * 4 / 1024**3  # FP32

    batch_size = 64
    seq_len = 240
    feature_dim = 200

    # 估算批次数据大小
    batch_size_gb = batch_size * seq_len * feature_dim * 4 / 1024**3

    # 梯度大小 ≈ 参数大小
    gradient_size = param_size

    # 优化器状态 (Adam需要2x参数)
    optimizer_size = param_size * 2

    total_gpu = param_size + batch_size_gb + gradient_size + optimizer_size

    print(f"  模型参数: ~{param_size:.2f} GB")
    print(f"  批次数据 (batch_size={batch_size}): ~{batch_size_gb:.2f} GB")
    print(f"  梯度: ~{gradient_size:.2f} GB")
    print(f"  优化器状态: ~{optimizer_size:.2f} GB")
    print(f"  预估总需求: ~{total_gpu:.2f} GB")

    if torch.cuda.is_available():
        available_gpu = torch.cuda.get_device_properties(0).total_memory / 1024**3
        if total_gpu > available_gpu * 0.9:
            print(f"  ⚠️  警告: 估算需求 {total_gpu:.1f}GB 接近显存上限 {available_gpu:.1f}GB")
            return False

    return True

def check_dataloader_workers():
    """检查DataLoader workers配置"""
    print("=" * 50)
    print("DataLoader配置建议:")
    cpu_count = os.cpu_count()
    print(f"  CPU核心数: {cpu_count}")
    print(f"  建议num_workers: {min(cpu_count // 2, 8)}")
    print(f"  ⚠️  Windows上过多的workers可能导致内存问题")
    return True

def simulate_memory_load():
    """模拟训练内存占用"""
    print("=" * 50)
    print("模拟训练内存占用测试:")

    try:
        if not torch.cuda.is_available():
            print("  跳过GPU测试")
            return False

        # 创建一个小模型测试
        device = torch.device('cuda')
        print(f"  分配测试张量到GPU...")

        # 逐步增加显存占用
        tensors = []
        for i in range(1, 11):
            size_mb = 500  # 每次500MB
            tensor = torch.randn(size_mb * 256 * 256 // 4, device=device)
            tensors.append(tensor)
            used = torch.cuda.memory_allocated(0) / 1024**3
            print(f"  步骤 {i}: 已使用 {used:.2f} GB")

            if used > 20:  # RTX 5090有24GB,测试到20GB
                print(f"  ✅ GPU显存测试通过 (达到 {used:.2f} GB)")
                break

        # 清理
        del tensors
        torch.cuda.empty_cache()
        print(f"  清理后显存: {torch.cuda.memory_allocated(0) / 1024**3:.3f} GB")
        return True

    except RuntimeError as e:
        print(f"  ❌ GPU测试失败: {e}")
        if "out of memory" in str(e):
            print("  → 显存不足,考虑减小batch_size")
        return False
    except Exception as e:
        print(f"  ❌ 未知错误: {e}")
        return False

def main():
    print("\n" + "=" * 50)
    print("训练崩溃诊断工具")
    print("=" * 50 + "\n")

    results = {
        "内存检查": check_memory(),
        "GPU检查": check_gpu(),
        "训练内存估算": estimate_training_memory(),
        "DataLoader配置": check_dataloader_workers(),
        "GPU压力测试": simulate_memory_load()
    }

    print("\n" + "=" * 50)
    print("诊断结果汇总:")
    print("=" * 50)
    for test, passed in results.items():
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"  {test}: {status}")

    print("\n" + "=" * 50)
    print("建议:")
    print("=" * 50)

    if not results["GPU压力测试"]:
        print("1. 减小batch_size: 从64降到32或16")
        print("2. 使用梯度累积代替大batch_size")
        print("3. 启用mixed precision训练 (torch.amp)")

    if not results["内存检查"]:
        print("4. 关闭其他占用内存的程序")
        print("5. 减少num_workers数量")

    print("\n其他可能原因:")
    print("- 电源供应不足 (RTX 5090功耗高)")
    print("- GPU驱动问题 (建议更新到最新驱动)")
    print("- 系统过热保护")
    print("- Windows VBS/Hyper-V冲突 (已修复)")

if __name__ == "__main__":
    main()
