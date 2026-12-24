#coding=utf8
import os
import requests
import numpy as np

def get_deepseek_embedding(text: str, api_key: str) -> np.ndarray:
    """
    调用DeepSeek Embedding API获取文本的向量表示
    接口兼容OpenAI标准[citation:4][citation:10]
    """
    url = os.environ.get("DEEPSEEK_EMBEDDING_URL")
    model = os.environ.get("DEEPSEEK_EMBEDDING_MODEL")
    if not url or not model:
        raise RuntimeError("Set DEEPSEEK_EMBEDDING_URL and DEEPSEEK_EMBEDDING_MODEL for this manual check")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    # 请求体格式兼容OpenAI标准[citation:4]
    payload = {
        "model": model,
        "input": text,  # 支持单个字符串或字符串列表[citation:2]
        "encoding_format": "float"  # 返回浮点数数组
    }

    # try:
    response = requests.post(url, headers=headers, json=payload)
    response.raise_for_status()  # 检查HTTP错误

    result = response.json()

    # 根据OpenAI兼容格式解析返回的向量[citation:4]
    # 返回的向量是一个高维数组，例如1536维[citation:2]
    embedding_vector = result["data"][0]["embedding"]
    return np.array(embedding_vector)

    # except requests.exceptions.RequestException as e:
    #     print(f"API调用失败: {e}")
    #     if hasattr(e.response, 'text'):
    #         print(f"错误详情: {e.response.text}")
    #     return None





if __name__ == "__main__":
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("Set DEEPSEEK_API_KEY to run this manual API check")
    print(get_deepseek_embedding("沪深A股", api_key))
