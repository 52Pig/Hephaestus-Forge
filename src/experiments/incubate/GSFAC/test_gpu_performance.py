import torch
import torch.nn as nn
import torch.optim as optim
import time
import numpy as np

# 检查 GPU 可用性
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")
print(f"GPU 名称: {torch.cuda.get_device_name(0)}")
print(f"CUDA 版本: {torch.version.cuda}")
print(f"cuDNN 版本: {torch.backends.cudnn.version()}")
print(f"PyTorch 版本: {torch.__version__}")

# 配置参数
config = {
    "batch_size": 256,  # 大 batch size 增加显存压力
    "image_size": 256,  # 大图像尺寸增加计算量
    "num_classes": 1000,  # 增加分类复杂度
    "num_epochs": 100,  # 长时间运行
    "precision": "mixed",  # 混合精度测试
    "warmup_steps": 50,  # 预热迭代次数
    "benchmark": True  # 启用 cuDNN 基准测试
}

# 启用 cuDNN 基准测试和确定性
torch.backends.cudnn.benchmark = config["benchmark"]
torch.backends.cudnn.deterministic = False


# 创建合成数据集
def create_synthetic_dataset():
    # 使用合成数据避免 I/O 瓶颈
    synthetic_data = torch.randn(
        10000, 3, config["image_size"], config["image_size"],
        device="cpu", dtype=torch.float32
    )
    synthetic_labels = torch.randint(
        0, config["num_classes"], (10000,),
        device="cpu",  dtype=torch.long
    )

    dataset = torch.utils.data.TensorDataset(synthetic_data, synthetic_labels)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        pin_memory=True,
        num_workers=0  # 避免 CPU 瓶颈
    )
    return dataloader


# 高性能模型架构 - 修复所有通道匹配问题
class GPUTortureModel(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()

        # 特征提取器
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2)
        )

        # 残差块组
        self.layer1 = self._make_layer(64, 128, 3)
        self.layer2 = self._make_layer(128, 256, 4, stride=2)
        self.layer3 = self._make_layer(256, 512, 6, stride=2)
        self.layer4 = self._make_layer(512, 1024, 3, stride=2)

        # 自适应池化
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # 全连接层
        self.fc = nn.Linear(1024, num_classes)

        # 辅助分类器（正确连接到256通道层）
        self.aux_classifier = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=1),  # 修复输入通道为256
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, num_classes)
        )

        # 初始化权重
        self._initialize_weights()

    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, stride))

        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # 主路径
        x = self.conv1(x)  # [B, 64, 64, 64]
        x = self.layer1(x)  # [B, 128, 64, 64]
        x = self.layer2(x)  # [B, 256, 32, 32]

        # 辅助分类器连接点 - 在256通道层
        aux = self.aux_classifier(x) if self.training else None

        x = self.layer3(x)  # [B, 512, 16, 16]
        x = self.layer4(x)  # [B, 1024, 8, 8]
        x = self.avgpool(x)  # [B, 1024, 1, 1]
        x = torch.flatten(x, 1)
        x = self.fc(x)  # [B, num_classes]

        return x, aux


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3,
            padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 下采样
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


# 初始化模型
model = GPUTortureModel(num_classes=config["num_classes"]).to(device)
print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")

# 兼容性AMP处理
if torch.__version__ >= "2.0":
    # PyTorch 2.0+ 使用新API
    scaler = torch.cuda.amp.GradScaler(enabled=(config["precision"] == "mixed"))
    autocast_ctx = torch.cuda.amp.autocast
else:
    # PyTorch 1.x 使用旧API
    scaler = torch.cuda.amp.GradScaler(enabled=(config["precision"] == "mixed"))
    autocast_ctx = torch.cuda.amp.autocast

# 损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

# 创建数据加载器
train_loader = create_synthetic_dataset()


# 预热函数
def warmup():
    print("开始 GPU 预热...")
    model.train()
    warmup_times = []

    for i in range(config["warmup_steps"]):
        start_time = time.time()

        # 创建合成数据批次
        inputs = torch.randn(
            config["batch_size"], 3, config["image_size"], config["image_size"],
            device=device, dtype=torch.float32
        )
        labels = torch.randint(
            0, config["num_classes"], (config["batch_size"],),
            device=device, dtype=torch.long
        )

        optimizer.zero_grad()

        # 混合精度作用域
        with autocast_ctx(enabled=(config["precision"] == "mixed")):
            outputs, aux_outputs = model(inputs)
            loss = criterion(outputs, labels)
            if aux_outputs is not None:
                loss += 0.3 * criterion(aux_outputs, labels)

        # 缩放梯度并反向传播
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # 记录时间
        iter_time = time.time() - start_time
        warmup_times.append(iter_time)

        if (i + 1) % 10 == 0:
            print(f"预热迭代 [{i + 1}/{config['warmup_steps']}] | "
                  f"时间: {iter_time:.4f}s | "
                  f"平均: {np.mean(warmup_times):.4f}s | "
                  f"最小: {min(warmup_times):.4f}s | "
                  f"最大: {max(warmup_times):.4f}s")

    print(f"预热完成! 平均迭代时间: {np.mean(warmup_times):.4f}s")


# 主训练循环
def main():
    print("开始 GPU 压力测试...")
    print(f"配置: {config}")

    # 预热 GPU
    warmup()

    # 重置计时器
    total_time = 0
    total_iterations = 0
    throughputs = []

    # 开始正式测试
    model.train()
    start_time = time.time()

    try:
        for epoch in range(config["num_epochs"]):
            epoch_start = time.time()

            for i, (inputs, labels) in enumerate(train_loader):
                iter_start = time.time()
                # 将数据移动到GPU - 添加这行代码
                inputs, labels = inputs.to(device), labels.to(device)
                # 前向传播
                optimizer.zero_grad()

                # 混合精度作用域
                with autocast_ctx(enabled=(config["precision"] == "mixed")):
                    outputs, aux_outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    if aux_outputs is not None:
                        loss += 0.3 * criterion(aux_outputs, labels)

                # 反向传播
                scaler.scale(loss).backward()

                # 梯度裁剪防止 NaN
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)

                # 更新参数
                scaler.step(optimizer)
                scaler.update()

                # 计算迭代时间
                iter_time = time.time() - iter_start
                total_time += iter_time
                total_iterations += 1

                # 计算吞吐量
                throughput = config["batch_size"] / iter_time
                throughputs.append(throughput)

                # 打印状态
                if (i + 1) % 10 == 0:
                    avg_throughput = np.mean(throughputs[-10:])
                    print(f"Epoch [{epoch + 1}/{config['num_epochs']}] | "
                          f"Iter [{i + 1}/{len(train_loader)}] | "
                          f"Loss: {loss.item():.4f} | "
                          f"Time: {iter_time:.4f}s | "
                          f"Throughput: {throughput:.2f} imgs/s | "
                          f"Avg: {avg_throughput:.2f} imgs/s")

            epoch_time = time.time() - epoch_start
            print(f"Epoch {epoch + 1} 完成 | 时间: {epoch_time:.2f}s | "
                  f"平均吞吐量: {np.mean(throughputs):.2f} imgs/s")

            # 更新学习率
            scheduler.step()

    except KeyboardInterrupt:
        print("测试被用户中断")

    finally:
        # 性能总结
        total_elapsed = time.time() - start_time
        avg_iter_time = total_time / total_iterations
        avg_throughput = np.mean(throughputs) if throughputs else 0

        print("\n" + "=" * 50)
        print("GPU 压力测试总结")
        print("=" * 50)
        print(f"总运行时间: {total_elapsed:.2f} 秒")
        print(f"总迭代次数: {total_iterations}")
        print(f"平均迭代时间: {avg_iter_time:.4f} 秒")
        print(f"平均吞吐量: {avg_throughput:.2f} 图像/秒")
        print(f"峰值显存使用: {torch.cuda.max_memory_allocated(device) / 1024 ** 3:.2f} GB")
        print(f"峰值显存保留: {torch.cuda.max_memory_reserved(device) / 1024 ** 3:.2f} GB")
        print("=" * 50)


if __name__ == "__main__":
    main()
#
# ==================================================
# GPU 压力测试总结
# ==================================================
# 总运行时间: 2633.13 秒
# 总迭代次数: 4000
# 平均迭代时间: 0.6216 秒
# 平均吞吐量: 546.11 图像/秒
# 峰值显存使用: 16.29 GB
# 峰值显存保留: 16.49 GB
# ==================================================