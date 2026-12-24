#coding=utf8
from transformers import AutoModel, AutoTokenizer
import torch

# 加载模型与分词器
# model_name = "deepseek-ai/deepseek-embed"
model_name = "deepseek-ai/DeepSeek-V3.2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name).cuda()

def get_embedding(text: str) -> torch.Tensor:
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).cpu().numpy()  # 平均池化得到句向量

# 示例文本
texts = [
    "DeepSeek发布新一代开源大模型",
    "阿里巴巴公布2024年财报",
    "The weather in New York is sunny today"
]

embeddings = [get_embedding(text) for text in texts]
print(f"嵌入维度: {embeddings[0].shape}")  # 输出: (1, 1024)