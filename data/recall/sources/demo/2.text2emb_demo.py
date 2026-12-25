import torch
import torch.nn as nn
import json
import sys
from transformers import BertTokenizer, BertModel


class TextEmbeddingGenerator:
    def __init__(self, model_name='bert-base-chinese'):
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name)
        self.model.eval()

        # 设备配置
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)

    def get_text_embedding(self, text, batch_size=32):
        """获取单个文本的嵌入向量"""
        if not text:
            return torch.zeros(768)  # BERT输出维度

        # 编码文本
        inputs = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=512,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # 移动到设备
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # 获取嵌入
        with torch.no_grad():
            outputs = self.model(**inputs)
            # 使用[CLS] token的嵌入作为句子表示
            embeddings = outputs.last_hidden_state[:, 0, :]

        return embeddings.cpu().squeeze()

    def process_json_data(self, json_data):
        """处理JSON数据，提取所有文本并生成嵌入"""
        results = {}

        for stock_code, stock_data in json_data.items():
            stock_info = {}

            # 1. 提取股票名称
            name = stock_data.get('i', {}).get('name', '')
            if name:
                name_embedding = self.get_text_embedding(name)
                stock_info['name_embedding'] = name_embedding.tolist()
                stock_info['name'] = name

            # 2. 提取所属板块
            xt_bk = stock_data.get('i', {}).get('xt_bk', [])
            if xt_bk:
                # 将板块列表转换为字符串
                bk_text = "，".join(xt_bk)
                bk_embedding = self.get_text_embedding(bk_text)
                stock_info['bk_embedding'] = bk_embedding.tolist()
                stock_info['bk_list'] = xt_bk

                # 也可以为每个板块单独生成嵌入
                bk_individual_embeddings = []
                for bk in xt_bk:
                    bk_emb = self.get_text_embedding(bk)
                    bk_individual_embeddings.append(bk_emb.tolist())
                stock_info['bk_individual_embeddings'] = bk_individual_embeddings

            # 3. 提取CSRC分类信息（如果有的话）
            # 可以从xt_bk中筛选出包含"CSRC"的项
            csrc_categories = [bk for bk in xt_bk if 'CSRC' in bk]
            if csrc_categories:
                csrc_text = "，".join(csrc_categories)
                csrc_embedding = self.get_text_embedding(csrc_text)
                stock_info['csrc_embedding'] = csrc_embedding.tolist()

            # 4. 提取SW分类信息（如果有的话）
            sw_categories = [bk for bk in xt_bk if 'SW' in bk]
            if sw_categories:
                sw_text = "，".join(sw_categories)
                sw_embedding = self.get_text_embedding(sw_text)
                stock_info['sw_embedding'] = sw_embedding.tolist()

            # 5. 组合所有文本生成整体嵌入
            all_text_parts = []
            if name:
                all_text_parts.append(f"股票名称：{name}")
            if xt_bk:
                all_text_parts.append(f"所属板块：{'，'.join(xt_bk)}")

            if all_text_parts:
                combined_text = "。".join(all_text_parts)
                combined_embedding = self.get_text_embedding(combined_text)
                stock_info['combined_embedding'] = combined_embedding.tolist()

            # 保存数值数据供参考
            stock_info['numeric_data'] = {
                'total_mv': stock_data.get('i', {}).get('total_mv'),
                'circ_mv': stock_data.get('i', {}).get('circ_mv'),
                'adj_factor': stock_data.get('i', {}).get('adj_factor')
            }

            results[stock_code] = stock_info

        return results


