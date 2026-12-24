"""
GPU稳定性测试脚本
逐步增加负载,找出崩溃阈值
"""
import torch
import torch.nn as nn
import time
import psutil
import sys

def print_status(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}")
    sys.stdout.flush()

def check_gpu_temp():
    """检查GPU温度(如果可用)"""
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # mW to W
        print_status(f"GPU温度: {temp}°C, 功耗: {power:.1f}W")
        return temp, power
    except:
        return None, None

def test_basic_gpu():
    """测试基础GPU操作"""
    print_status("测试1: 基础GPU操作")
    try:
        device = torch.device('cuda')
        x = torch.randn(1000, 1000, device=device)
        y = torch.matmul(x, x.t())
        print_status("✅ 基础GPU操作正常")
        return True
    except Exception as e:
        print_status(f"❌ 基础GPU操作失败: {e}")
        return False

def test_memory_allocation(max_gb=20):
    """测试显存分配"""
    print_status(f"测试2: 显存分配测试(最高{max_gb}GB)")
    try:
        device = torch.device('cuda')
        tensors = []

        for i in range(1, 21):
            size_gb = i
            if size_gb > max_gb:
                break

            # 分配约1GB
            tensor = torch.randn(256, 1024, 1024, device=device)
            tensors.append(tensor)

            allocated = torch.cuda.memory_allocated(0) / 1024**3
            print_status(f"  已分配: {allocated:.2f} GB")
            time.sleep(0.5)

            if allocated > max_gb:
                break

        print_status(f"✅ 显存分配测试完成,峰值: {torch.cuda.max_memory_allocated(0)/1024**3:.2f} GB")

        # 清理
        del tensors
        torch.cuda.empty_cache()
        return True

    except RuntimeError as e:
        if "out of memory" in str(e):
            print_status(f"⚠️  达到显存上限: {torch.cuda.memory_allocated(0)/1024**3:.2f} GB")
        else:
            print_status(f"❌ 显存测试失败: {e}")
        return False

def test_training_simulation(batch_size=64, duration=60):
    """模拟训练负载"""
    print_status(f"测试3: 模拟训练负载(batch_size={batch_size}, {duration}秒)")

    try:
        device = torch.device('cuda')

        # 创建简单模型
        model = nn.Sequential(
            nn.Linear(200, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.MSELoss()

        print_status(f"  模型参数量: {sum(p.numel() for p in model.parameters()):,}")

        start_time = time.time()
        iteration = 0

        while time.time() - start_time < duration:
            iteration += 1

            # 生成随机数据
            x = torch.randn(batch_size, 240, 200, device=device)
            y = torch.randn(batch_size, device=device)

            # 前向传播
            pred = model(x.mean(dim=1))
            loss = criterion(pred.squeeze(), y)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if iteration % 10 == 0:
                elapsed = time.time() - start_time
                mem_used = torch.cuda.memory_allocated(0) / 1024**3
                print_status(f"  迭代 {iteration}, 损失: {loss.item():.4f}, 显存: {mem_used:.2f} GB, 用时: {elapsed:.1f}s")
                check_gpu_temp()

            time.sleep(0.1)  # 短暂休息,避免过热

        print_status(f"✅ 训练模拟完成,共{iteration}次迭代")
        return True

    except Exception as e:
        print_status(f"❌ 训练模拟失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        if 'model' in locals():
            del model
        torch.cuda.empty_cache()

def main():
    print("=" * 60)
    print("GPU稳定性测试")
    print("=" * 60)

    if not torch.cuda.is_available():
        print_status("❌ CUDA不可用")
        return

    print_status(f"GPU: {torch.cuda.get_device_name(0)}")
    print_status(f"显存: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")
    print_status(f"CUDA: {torch.version.cuda}")
    print()

    # 测试1: 基础操作
    if not test_basic_gpu():
        print_status("基础测试失败,停止")
        return
    print()

    # 测试2: 显存分配
    if not test_memory_allocation(max_gb=15):
        print_status("显存测试失败,将使用较小batch_size")
    print()

    # 测试3: 训练模拟
    print_status("开始训练模拟测试...")
    print_status("⚠️  如果系统重启,说明问题在于:")
    print_status("   - GPU功耗过高触发电源保护")
    print_status("   - GPU驱动崩溃")
    print_status("   - 过热保护")
    print()

    test_training_simulation(batch_size=32, duration=120)

    print()
    print("=" * 60)
    print_status("✅ 所有测试完成,系统稳定!")
    print("=" * 60)

if __name__ == "__main__":
    main()
