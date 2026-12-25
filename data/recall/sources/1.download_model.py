# 1_download_model.py - 这个脚本用来下载模型
import os
import sys

# ========== 清除代理设置 ==========
os.environ.pop('HTTP_PROXY', None)
os.environ.pop('HTTPS_PROXY', None)
os.environ.pop('http_proxy', None)
os.environ.pop('https_proxy', None)

# ========== 设置超时和重试 ==========
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '120'  # 增加超时时间
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'  # 禁用遥测

# ========== 使用国内镜像 ==========
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from transformers import AutoTokenizer, AutoModel
import requests

# 创建缓存目录
cache_dir = './model_cache'
os.makedirs(cache_dir, exist_ok=True)

print("=" * 60)
print("开始下载 BERT 模型")
print("=" * 60)

# 测试网络连接
print("测试网络连接...")
try:
    response = requests.get("https://hf-mirror.com", timeout=10)
    print(f"✓ 可以连接到镜像站 (状态码: {response.status_code})")
except Exception as e:
    print(f"✗ 网络连接失败: {e}")
    print("请检查网络连接或代理设置")
    exit(1)

# 下载模型
try:
    print("\n开始下载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        'bert-base-multilingual-cased',
        cache_dir=cache_dir,
        force_download=True,  # 强制重新下载
        resume_download=True  # 支持断点续传
    )
    print("✓ tokenizer 下载完成")

    print("\n开始下载模型...")
    model = AutoModel.from_pretrained(
        'bert-base-multilingual-cased',
        cache_dir=cache_dir,
        force_download=True,
        resume_download=True
    )
    print("✓ 模型下载完成")

    # 保存到指定目录
    target_dir = './model_cache/bert-base-multilingual-cased'
    os.makedirs(target_dir, exist_ok=True)

    # 移动文件
    import shutil
    from pathlib import Path

    # 查找下载的文件
    source_dir = Path(cache_dir) / 'models--bert-base-multilingual-cased'
    if source_dir.exists():
        # 查找最新的snapshot
        snapshots_dir = source_dir / 'snapshots'
        if snapshots_dir.exists():
            snapshots = list(snapshots_dir.iterdir())
            if snapshots:
                latest_snapshot = snapshots[0]

                # 复制所有文件到目标目录
                for file in latest_snapshot.iterdir():
                    shutil.copy2(file, target_dir)

                print(f"\n✓ 模型已保存到: {os.path.abspath(target_dir)}")
                print("文件列表:")
                for file in os.listdir(target_dir):
                    file_path = os.path.join(target_dir, file)
                    size = os.path.getsize(file_path) / 1024 / 1024
                    print(f"  {file}: {size:.2f} MB")

    # 测试加载
    print("\n测试本地加载...")
    tokenizer_local = AutoTokenizer.from_pretrained(target_dir, local_files_only=True)
    model_local = AutoModel.from_pretrained(target_dir, local_files_only=True)
    print("✓ 本地加载测试成功")

except Exception as e:
    print(f"\n下载失败: {e}")
    print("\n备用方案：手动下载")
    print("1. 访问: https://hf-mirror.com/bert-base-multilingual-cased")
    print("2. 下载以下文件:")
    print("   - config.json")
    print("   - pytorch_model.bin")
    print("   - tokenizer.json")
    print("   - vocab.txt")
    print("   - tokenizer_config.json")
    print(f"3. 放到目录: {target_dir}")