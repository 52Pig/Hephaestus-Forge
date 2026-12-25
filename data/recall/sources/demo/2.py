import os
import time
from typing import List, Optional

# 设置环境变量
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 使用国内镜像
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'  # 禁用符号链接警告
os.environ['TRANSFORMERS_OFFLINE'] = '0'  # 确保在线模式

import torch
from transformers import BertTokenizer, BertModel
import warnings

warnings.filterwarnings('ignore')


class TextEmbeddingGenerator:
    def __init__(self, model_name='bert-base-chinese', timeout=30):
        """初始化BERT模型和tokenizer，增加超时机制"""
        self.model_name = model_name
        self.timeout = timeout
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        print(f"正在加载模型 {model_name}...")
        print(f"使用设备: {self.device}")

        # 尝试加载模型，增加超时和重试机制
        self.model, self.tokenizer = self._load_model_with_retry()

        print("模型加载完成！")

    def _load_model_with_retry(self, max_retries=3):
        """带重试机制的模型加载"""
        for attempt in range(max_retries):
            try:
                print(f"尝试加载模型 (第{attempt + 1}次)...")

                # 设置超时
                import socket
                socket.setdefaulttimeout(self.timeout)

                # 加载tokenizer和model
                tokenizer = BertTokenizer.from_pretrained(
                    self.model_name,
                    cache_dir='../model_cache'  # 指定缓存目录
                )

                model = BertModel.from_pretrained(
                    self.model_name,
                    cache_dir='../model_cache'
                )

                model = model.to(self.device)
                model.eval()

                return model, tokenizer

            except Exception as e:
                print(f"加载失败: {str(e)}")
                if attempt < max_retries - 1:
                    print(f"等待{2 ** attempt}秒后重试...")
                    time.sleep(2 ** attempt)
                else:
                    print("所有重试都失败了！")
                    # 尝试使用更小的模型或本地模型
                    return self._load_fallback_model()

        return None, None

    def _load_fallback_model(self):
        """加载备用模型"""
        print("尝试加载备用模型...")
        try:
            # 尝试更小的模型
            fallback_model = 'bert-base-multilingual-cased'
            print(f"使用备用模型: {fallback_model}")

            tokenizer = BertTokenizer.from_pretrained(fallback_model)
            model = BertModel.from_pretrained(fallback_model)
            model = model.to(self.device)
            model.eval()
            return model, tokenizer
        except:
            print("备用模型也加载失败，请检查网络连接")
            raise

    def get_text_embedding(self, text: str) -> torch.Tensor:
        """获取单个文本的BERT嵌入向量（使用CLS token）"""
        if not text or not text.strip():
            return torch.zeros(768)

        try:
            # 对文本进行编码
            inputs = self.tokenizer(
                text,
                add_special_tokens=True,
                max_length=128,  # 减少长度加快处理
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )

            # 移动到设备
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # 前向传播（不计算梯度）
            with torch.no_grad():
                outputs = self.model(**inputs)
                # 使用[CLS] token的表示作为整个句子的嵌入
                embeddings = outputs.last_hidden_state[:, 0, :]

            # 返回CPU上的结果
            return embeddings.cpu().squeeze()

        except Exception as e:
            print(f"生成嵌入时出错: {str(e)}")
            return torch.zeros(768)

    def get_embeddings_batch(self, texts: List[str], batch_size: int = 8) -> List[torch.Tensor]:
        """批量获取文本嵌入"""
        embeddings = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = []

            for text in batch_texts:
                emb = self.get_text_embedding(text)
                batch_embeddings.append(emb)

            embeddings.extend(batch_embeddings)

        return embeddings

    def test_model(self):
        """测试模型是否能正常工作"""
        print("=" * 50)
        print("测试模型功能...")
        print("=" * 50)

        test_texts = [
            "这是一个测试句子",
            "机器学习很有趣",
            "自然语言处理"
        ]

        for text in test_texts:
            embedding = self.get_text_embedding(text)
            print(f"文本: '{text}'")
            print(f"  嵌入形状: {embedding.shape}")
            print(f"  嵌入范数: {embedding.norm().item():.4f}")
            print("-" * 30)

        print("模型测试完成！")
        return True


def test_simple():
    """最简单的测试函数"""
    print("=" * 50)
    print("开始测试文本嵌入生成器")
    print("=" * 50)

    # 创建文本嵌入生成器
    print("初始化模型...")
    teg = TextEmbeddingGenerator()

    # 测试模型功能
    teg.test_model()


def test_with_local_model():
    """测试使用本地缓存的模型"""
    print("\n" + "=" * 50)
    print("尝试使用本地模型")
    print("=" * 50)

    # 首先检查是否有本地缓存
    cache_path = '../model_cache'
    if os.path.exists(cache_path):
        print(f"找到模型缓存目录: {cache_path}")

        # 列出缓存文件
        import glob
        model_files = glob.glob(os.path.join(cache_path, "**"), recursive=True)
        print(f"找到 {len(model_files)} 个缓存文件")

        if len(model_files) > 10:  # 如果有足够多的文件，可能模型已下载
            print("似乎有缓存的模型，尝试加载...")
            try:
                # 尝试从缓存加载
                tokenizer = BertTokenizer.from_pretrained('bert-base-chinese', cache_dir=cache_path)
                model = BertModel.from_pretrained('bert-base-chinese', cache_dir=cache_path)

                model.eval()
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                model = model.to(device)

                print("成功从缓存加载模型！")

                # 测试 - 修复设备不匹配问题
                inputs = tokenizer("测试", return_tensors="pt")
                # 将输入也移动到相同的设备
                inputs = {k: v.to(device) for k, v in inputs.items()}

                with torch.no_grad():
                    outputs = model(**inputs)
                print(f"输出形状: {outputs.last_hidden_state.shape}")

                # 计算CLS token的嵌入
                cls_embedding = outputs.last_hidden_state[:, 0, :]
                print(f"CLS嵌入形状: {cls_embedding.shape}")
                print(f"CLS嵌入范数: {cls_embedding.norm().item():.4f}")

            except Exception as e:
                print(f"从缓存加载失败: {str(e)}")
    else:
        print("没有找到模型缓存")


def test_batch_processing():
    """测试批量处理功能"""
    print("\n" + "=" * 50)
    print("测试批量处理")
    print("=" * 50)

    teg = TextEmbeddingGenerator()

    # 测试批量文本
    test_texts = [
        "今天天气很好",
        "我喜欢学习人工智能",
        "Python编程语言",
        "深度学习模型",
        "自然语言处理技术",
        "计算机视觉应用",
        "机器学习算法",
        "大数据分析"
    ]

    print(f"处理 {len(test_texts)} 个文本...")

    # 单个处理
    start_time = time.time()
    single_embeddings = []
    for text in test_texts:
        emb = teg.get_text_embedding(text)
        single_embeddings.append(emb)
    single_time = time.time() - start_time

    # 批量处理
    start_time = time.time()
    batch_embeddings = teg.get_embeddings_batch(test_texts, batch_size=4)
    batch_time = time.time() - start_time

    print(f"单个处理时间: {single_time:.2f}秒")
    print(f"批量处理时间: {batch_time:.2f}秒")
    print(f"加速比: {single_time / batch_time:.2f}倍")

    # 验证结果一致性
    for i, (single, batch) in enumerate(zip(single_embeddings, batch_embeddings)):
        diff = torch.norm(single - batch).item()
        if diff < 1e-6:
            print(f"文本{i + 1}: 结果一致")
        else:
            print(f"文本{i + 1}: 结果不一致, 差异: {diff}")


if __name__ == "__main__":
    # 首先测试网络连接
    print("检查网络连接...")
    try:
        import requests

        response = requests.get('https://hf-mirror.com', timeout=5)
        print(f"网络连接正常，状态码: {response.status_code}")
    except Exception as e:
        print(f"网络连接失败: {str(e)}")
        print("请检查网络连接或代理设置")

    # 运行简单测试
    test_simple()

    # 测试批量处理
    test_batch_processing()

    # 测试本地模型
    test_with_local_model()


    ## 测试文本向量
    generator = TextEmbeddingGenerator()
    embeddings = generator.get_text_embedding("你的文本")
    print(embeddings)


    ## 测试批量向量
    # texts = ["文本1", "文本2", "文本3"]
    # texts = [
    #     "今天天气很好",
    #     "我喜欢学习人工智能",
    #     "Python编程语言",
    #     "深度学习模型",
    #     "自然语言处理技术",
    #     "计算机视觉应用",
    #     "机器学习算法",
    #     "大数据分析"
    # ]
    # embeddings = generator.get_embeddings_batch(texts, batch_size=4)
    # print(embeddings)