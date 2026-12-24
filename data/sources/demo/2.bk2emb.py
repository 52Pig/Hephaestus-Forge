import os

# 设置环境变量
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 使用国内镜像
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'  # 禁用符号链接警告

import torch
from transformers import BertTokenizer, BertModel


class TextEmbeddingGenerator:
    def __init__(self, model_name='bert-base-chinese'):
        """初始化BERT模型和tokenizer"""
        # 直接从镜像源加载，无需特殊处理
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name)

        self.model.eval()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)

        print(f"模型加载完成，使用设备: {self.device}")
        print(f"模型参数数量: {sum(p.numel() for p in self.model.parameters()):,}")

    def get_text_embedding(self, text):
        """获取单个文本的BERT嵌入向量（使用CLS token）"""
        if not text or not text.strip():
            return torch.zeros(768)

        # 对文本进行编码
        inputs = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=512,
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

    def batch_get_embeddings(self, texts):
        """批量获取文本嵌入（更高效）"""
        if not texts:
            return []

        # 批量编码
        inputs = self.tokenizer(
            texts,
            add_special_tokens=True,
            max_length=512,
            padding=True,
            truncation=True,
            return_tensors='pt'
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            embeddings = outputs.last_hidden_state[:, 0, :]

        return embeddings.cpu()


def cosine_similarity(vec1, vec2):
    """计算余弦相似度"""
    return torch.cosine_similarity(vec1.unsqueeze(0), vec2.unsqueeze(0)).item()


if __name__ == "__main__":
    # 创建文本嵌入生成器
    teg = TextEmbeddingGenerator()

    # 测试文本
    texts = [
        "北京的鲜花",
        "上海的鲜花",
        "美丽的风景",
        "今天天气很好"
    ]

    # 计算每个文本的嵌入
    embeddings = []
    for text in texts:
        emb = teg.get_text_embedding(text)
        embeddings.append(emb)
        print(f"文本: '{text}'")
        print(f"嵌入形状: {emb.shape}")
        print(f"嵌入范数: {emb.norm().item():.4f}")
        print("-" * 50)

    # 计算相似度矩阵
    print("\n相似度矩阵:")
    for i in range(len(texts)):
        row = []
        for j in range(len(texts)):
            sim = cosine_similarity(embeddings[i], embeddings[j])
            row.append(f"{sim:.4f}")
        print(f"{texts[i]:15} | {' '.join(row)}")