from sentence_transformers import SentenceTransformer
import torch

# 指定模型，会自动通过镜像下载
# model = SentenceTransformer('BAAI/bge-large-zh-v1.5', device='cuda' if torch.cuda.is_available() else 'cpu')
model = SentenceTransformer('BAAI/bge-large-zh-v1.5', device='cpu')

def get_embedding(text: str):
    # 该库已内部完成编码和池化，直接返回句向量
    return model.encode(text, normalize_embeddings=True) # normalize_embeddings可选，用于归一化向量




text = "沪深A股"
res = get_embedding(text)
print(res)