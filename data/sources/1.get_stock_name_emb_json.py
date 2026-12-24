# coding=utf8
import os
import time
import json
import configparser
import requests
from xtquant import xtdata

# 设置环境变量 - 强制离线模式
os.environ['TRANSFORMERS_OFFLINE'] = '1'  # 强制离线
os.environ['HF_DATASETS_OFFLINE'] = '1'  # 数据集离线
os.environ['HF_EVALUATE_OFFLINE'] = '1'  # 评估离线
os.environ['HF_HUB_OFFLINE'] = '1'  # 额外添加这个

config = configparser.ConfigParser()
config.read('../conf/config.ini', encoding="utf8")

out_path = config.get("get_stock_emb_json", "out_path")
out_file = config.get("get_stock_emb_json", "out_file")
print("out_path:" + out_path)
print("out_file:" + out_file)

# ********************************************************
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

# 一次性初始化
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# ========== 关键修改：明确指定本地模型路径 ==========
# 使用你下载的模型的具体路径
MODEL_PATH = "./model_cache/bert-base-multilingual-cased"
print(f"尝试从本地加载模型: {MODEL_PATH}")

# 检查模型文件是否存在
if not os.path.exists(MODEL_PATH):
    print(f"错误: 模型目录不存在: {MODEL_PATH}")
    print("请确保模型已下载到该目录")
    print("运行过 download_model.py 吗？")
    exit(1)

# 列出模型文件
print("模型目录中的文件:")
for file in os.listdir(MODEL_PATH):
    file_path = os.path.join(MODEL_PATH, file)
    if os.path.isfile(file_path):
        size = os.path.getsize(file_path) / 1024 / 1024
        print(f"  {file}: {size:.2f} MB")

# 强制使用本地文件，不检查远程
try:
    # 关键修改：使用本地路径而不是模型名称
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,  # 使用本地路径
        local_files_only=True
    )
    model = AutoModel.from_pretrained(
        MODEL_PATH,  # 使用本地路径
        local_files_only=True
    ).to(device).eval()

    print("✓ 成功从本地加载模型")

except Exception as e:
    print(f"从本地缓存加载失败: {e}")
    print(f"请确保模型已下载到 {MODEL_PATH} 目录")
    print("目录结构应该是:")
    print(f"  {MODEL_PATH}/")
    print(f"    ├── config.json")
    print(f"    ├── model.safetensors (或 pytorch_model.bin)")
    print(f"    ├── tokenizer.json")
    print(f"    ├── tokenizer_config.json")
    print(f"    └── vocab.txt")
    exit(1)

# 板块输出维度设置为16，添加投影层从768转成16维
output_dim = 16
projection = nn.Linear(768, output_dim).to(device).eval()

# 初始化投影层权重（避免全零）
with torch.no_grad():
    nn.init.xavier_uniform_(projection.weight)
    nn.init.zeros_(projection.bias)


# 核心函数
def embed_text(text):
    inputs = tokenizer(
        text,
        return_tensors='pt',
        padding=True,
        truncation=True,
        max_length=128
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        cls_embedding = outputs.last_hidden_state[:, 0, :]  # [1, 768]
        # 降维到16维
        reduced = projection(cls_embedding)  # [1, 16]
        return reduced.cpu().squeeze().tolist()  # 转换为Python列表


def embed_text_with_mean(text):
    """使用均值池化获取更好的句子表示"""
    inputs = tokenizer(
        text,
        return_tensors='pt',
        padding=True,
        truncation=True,
        max_length=128
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        # 均值池化：考虑所有token的均值
        # 注意：排除padding tokens
        attention_mask = inputs['attention_mask']
        token_embeddings = outputs.last_hidden_state

        # 扩展attention_mask以匹配嵌入维度
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(
            token_embeddings.size()).float()

        # 加权求和
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)

        mean_embedding = sum_embeddings / sum_mask

        # 降维
        reduced = projection(mean_embedding)
        return reduced.cpu().squeeze().tolist()


import torch
import torch.nn.functional as F


def embed_text_with_mean_normalized(text, normalize=True):
    """使用均值池化并可选归一化"""
    inputs = tokenizer(
        text,
        return_tensors='pt',
        padding=True,
        truncation=True,
        max_length=128
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        attention_mask = inputs['attention_mask']
        token_embeddings = outputs.last_hidden_state

        input_mask_expanded = attention_mask.unsqueeze(-1).expand(
            token_embeddings.size()).float()

        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)

        mean_embedding = sum_embeddings / sum_mask
        reduced = projection(mean_embedding)  # [1, 32]

        # 可选：归一化
        if normalize:
            # L2归一化（单位向量）
            reduced = F.normalize(reduced, p=2, dim=1)
            # 或者标准化（均值0，标准差1）
            # reduced = (reduced - reduced.mean()) / (reduced.std() + 1e-8)

        return reduced.cpu().squeeze().tolist()

def detailed_diagnosis(text1, text2):
    """详细诊断两个文本的嵌入生成过程"""
    print("=" * 60)
    print(f"详细诊断: '{text1}' vs '{text2}'")
    print("=" * 60)

    # 1. 分词对比
    print("\n1. 分词对比:")
    tokens1 = tokenizer.tokenize(text1)
    tokens2 = tokenizer.tokenize(text2)
    print(f"  '{text1}' → {tokens1}")
    print(f"  '{text2}' → {tokens2}")
    print(f"  分词相同? {tokens1 == tokens2}")

    # 2. Token IDs对比
    print("\n2. Token IDs对比:")
    inputs1 = tokenizer(text1, return_tensors='pt', max_length=128)
    inputs2 = tokenizer(text2, return_tensors='pt', max_length=128)
    print(f"  '{text1}' token IDs: {inputs1['input_ids'][0].tolist()[:10]}...")
    print(f"  '{text2}' token IDs: {inputs2['input_ids'][0].tolist()[:10]}...")

    # 3. 检查投影层权重
    print("\n3. 投影层权重检查:")
    print(f"  投影层类型: {type(projection)}")
    print(f"  权重形状: {projection.weight.shape}")
    print(f"  偏置形状: {projection.bias.shape}")

    # 检查权重是否全零或相同
    weight_norm = torch.norm(projection.weight).item()
    print(f"  权重范数: {weight_norm:.6f}")

    # 4. 完整的嵌入过程
    print("\n4. 嵌入生成过程:")

    # 获取BERT原始输出
    inputs1 = tokenizer(text1, return_tensors='pt', max_length=128).to(device)
    inputs2 = tokenizer(text2, return_tensors='pt', max_length=128).to(device)

    with torch.no_grad():
        # BERT输出
        outputs1 = model(**inputs1)
        outputs2 = model(**inputs2)

        # CLS token
        cls1 = outputs1.last_hidden_state[:, 0, :]
        cls2 = outputs2.last_hidden_state[:, 0, :]

        print(f"  CLS token形状: {cls1.shape}")
        print(f"  CLS token余弦相似度: {torch.cosine_similarity(cls1, cls2).item():.6f}")

        # 均值池化
        def mean_pooling(outputs, attention_mask):
            token_embeddings = outputs.last_hidden_state
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            return sum_embeddings / sum_mask

        mean1 = mean_pooling(outputs1, inputs1['attention_mask'])
        mean2 = mean_pooling(outputs2, inputs2['attention_mask'])

        print(f"  均值池化余弦相似度: {torch.cosine_similarity(mean1, mean2).item():.6f}")

        # 投影层输出
        proj1 = projection(mean1)
        proj2 = projection(mean2)

        print(f"  投影后16维余弦相似度: {torch.cosine_similarity(proj1, proj2).item():.6f}")

        # 检查是否完全相同
        is_identical = torch.allclose(proj1, proj2, rtol=1e-5, atol=1e-5)
        print(f"  16维向量完全相同? {is_identical}")

        if is_identical:
            print(f"  向量1: {proj1[0].tolist()}")
            print(f"  向量2: {proj2[0].tolist()}")

            # 检查差异
            diff = torch.abs(proj1 - proj2)
            max_diff = torch.max(diff).item()
            print(f"  最大差异: {max_diff:.10f}")


# 调用诊断
detailed_diagnosis("沪深A股", "沪深B股")

# 测试模型是否正常工作
print("\n" + "=" * 60)
print("测试模型功能...")
print("=" * 60)

test_texts = ["沪深A股", "创业板", "上证指数", "科技板块"]
for text in test_texts:
    try:
        # emb = embed_text_with_mean(text)
        emb = embed_text_with_mean_normalized(text)
        print(f"'{text}' -> 嵌入维度: {len(emb)}, 前3个值: {emb[:3]}")
    except Exception as e:
        print(f"生成 '{text}' 的嵌入失败: {e}")

print("\n" + "=" * 60)
print("开始处理板块数据...")
print("=" * 60)

# **********************************************************************
#xtdata.download_sector_data()

filename = config.get("get_stock_emb_json", "input_file")
out_path = config.get("get_stock_emb_json", "out_path")
out_file = config.get("get_stock_emb_json", "out_file")
print("input_file:"+filename)
print("out_path:"+out_path)
print("out_file:"+out_file)
f_set = set()
ds = ""
for i, line in enumerate(open(filename)):
    line = line.rstrip('\r\n')
    lines = line.split(",")
    if len(lines) < 4:
        continue
    code = lines[1].strip()
    if len(code) == 0 or code == "code":
        continue
    f_set.add(code)


## 尽可能全的取全市场数据
print("-------全市场---------", len(xtdata.get_stock_list_in_sector('沪深京A股')))
quan = xtdata.get_stock_list_in_sector('沪深京A股')
hs = xtdata.get_stock_list_in_sector('沪深A股')
sh = xtdata.get_stock_list_in_sector("上证A股")
sz = xtdata.get_stock_list_in_sector("深证A股")
cy = xtdata.get_stock_list_in_sector("创业板")
kc = xtdata.get_stock_list_in_sector("科创板")
bz = xtdata.get_stock_list_in_sector("北证A股")
all_stock = list(set(quan + hs + sh + sz + cy + kc + bz + list(f_set)))
# print(f"all_size:{len(all_stock)}")
#quit()


index_dict = dict()
emb_dict = dict()

print(f"开始处理 {len(all_stock)} 个股...")

for i, code in enumerate(all_stock):
    # print(f"处理 {i + 1}/{len(sector_list)}: {sector}")

    instrument_info = xtdata.get_instrument_detail(code)
    stock_name = ""
    if instrument_info is not None:
        float_shares = instrument_info.get("FloatVolume", 0)
        total_shares = instrument_info.get("TotalVolume", 0)
        stock_name = instrument_info.get("InstrumentName", "")
    if len(stock_name) == 0:
        continue

    index_dict[code] = (i + 1)

    try:
        # emb = embed_text(sector)
        emb = embed_text_with_mean(stock_name)
        emb_dict[code] = {"name":stock_name, "emb": emb}
    except Exception as e:
        print(f"处理 {code} 时出错: {e}")
        # # 使用随机向量作为占位符
        # import numpy as np
        #
        # emb_dict[code] = np.random.randn(output_dim).tolist()

print(f"处理完成，共生成 {len(emb_dict)} 个嵌入向量")

# 保存结果
if len(emb_dict) > 0:
    output_file = os.path.join(out_path, out_file + ".json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(emb_dict, f, ensure_ascii=False, indent=4)
    print(f"结果已保存到 {output_file}")

    meta_file = os.path.join(out_path, out_file + '.meta')
    with open(meta_file, 'w', encoding="utf8") as f:
        json.dump(index_dict, f, ensure_ascii=False, indent=4)
    print(f"元数据已保存到 {meta_file}")
else:
    print("没有生成任何嵌入向量，跳过保存")