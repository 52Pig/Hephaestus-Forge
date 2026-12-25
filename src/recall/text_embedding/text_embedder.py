# coding=utf8
"""
文本语义嵌入模块 —— 使用 BERT 将文本型特征（股票名、板块名、题材名等）转为固定维度向量。
参考: data_source/1.get_bk__emb_json.py

用法:
    embedder = TextEmbedder()                # 初始化并加载模型
    vec = embedder.embed("贵州茅台")          # 单个文本 → [16 floats]
    vecs = embedder.embed_batch(["文本1", "文本2"])  # 批量
    d = embedder.embed_dict(["文本A", "文本B"])     # → {text: [16 floats]}
"""

import os
import json
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# 强制离线
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel


class TextEmbedder:
    """单例文本嵌入器 —— 加载一次 BERT，供全流程复用。"""

    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, model_path: str = None, output_dim: int = 16, device: str = None):
        if self._initialized:
            return
        self._initialized = True

        self.output_dim = output_dim
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path or os.path.join(
            os.path.dirname(os.path.dirname(__file__)), 'model_cache', 'bert-base-multilingual-cased'
        )

        logger.info(f"TextEmbedder: loading BERT from {self.model_path}")
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"BERT model not found at {self.model_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        self.bert = AutoModel.from_pretrained(self.model_path, local_files_only=True).to(self.device).eval()
        self.projection = nn.Linear(768, self.output_dim).to(self.device).eval()
        with torch.no_grad():
            nn.init.xavier_uniform_(self.projection.weight)
            nn.init.zeros_(self.projection.bias)

        # 嵌入缓存
        self._cache: Dict[str, List[float]] = {}
        logger.info(f"TextEmbedder ready (output_dim={output_dim}, device={self.device})")

    @torch.no_grad()
    def embed(self, text: str, normalize: bool = True) -> List[float]:
        """单个文本 → embedding."""
        if not text or not text.strip():
            return [0.0] * self.output_dim
        if text in self._cache:
            return self._cache[text]

        inputs = self.tokenizer(
            text, return_tensors='pt', padding=True, truncation=True, max_length=128
        ).to(self.device)

        outputs = self.bert(**inputs)
        # 均值池化
        attention_mask = inputs['attention_mask']
        token_embeddings = outputs.last_hidden_state
        mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * mask_expanded, 1)
        sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
        mean_emb = sum_embeddings / sum_mask

        # 投影 + 可选归一化
        reduced = self.projection(mean_emb)
        if normalize:
            reduced = F.normalize(reduced, p=2, dim=1)

        vec = reduced.cpu().squeeze().tolist()
        self._cache[text] = vec
        return vec

    @torch.no_grad()
    def embed_raw(self, text: str) -> List[float]:
        """返回原始 768-dim BERT 均值池化向量（无投影层），供 Adapter 使用。"""
        if not text or not text.strip():
            return [0.0] * 768
        cache_key = f'__raw__{text}'
        if cache_key in self._cache:
            return self._cache[cache_key]
        inputs = self.tokenizer(
            text, return_tensors='pt', padding=True, truncation=True, max_length=128
        ).to(self.device)
        outputs = self.bert(**inputs)
        attention_mask = inputs['attention_mask']
        token_embeddings = outputs.last_hidden_state
        mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * mask_expanded, 1)
        sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
        mean_emb = sum_embeddings / sum_mask  # [1, 768]
        vec = mean_emb.cpu().squeeze().tolist()
        self._cache[cache_key] = vec
        return vec

    @torch.no_grad()
    def embed_raw_batch(self, texts: List[str], chunk_size: int = 32) -> List[List[float]]:
        """批量返回原始 768-dim BERT 向量（分批处理，避免 OOM）。"""
        results = []
        uncached_texts = []
        uncached_indices = []
        for i, t in enumerate(texts):
            if not t or not t.strip():
                results.append([0.0] * 768)
            else:
                cache_key = f'__raw__{t}'
                if cache_key in self._cache:
                    results.append(self._cache[cache_key])
                else:
                    results.append(None)
                    uncached_texts.append(t)
                    uncached_indices.append(i)
        # 分批处理未缓存文本
        for chunk_start in range(0, len(uncached_texts), chunk_size):
            chunk_texts = uncached_texts[chunk_start:chunk_start + chunk_size]
            chunk_indices = uncached_indices[chunk_start:chunk_start + chunk_size]
            if not chunk_texts:
                continue
            inputs = self.tokenizer(
                chunk_texts, return_tensors='pt', padding=True, truncation=True, max_length=128
            ).to(self.device)
            outputs = self.bert(**inputs)
            attention_mask = inputs['attention_mask']
            token_embeddings = outputs.last_hidden_state
            mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            sum_embeddings = torch.sum(token_embeddings * mask_expanded, 1)
            sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
            mean_emb = sum_embeddings / sum_mask  # [chunk, 768]
            vecs = mean_emb.cpu().tolist()
            for idx, text, vec in zip(chunk_indices, chunk_texts, vecs):
                cache_key = f'__raw__{text}'
                self._cache[cache_key] = vec
                results[idx] = vec
        return results

    @torch.no_grad()
    def embed_batch(self, texts: List[str], normalize: bool = True, chunk_size: int = 32) -> List[List[float]]:
        """批量文本 → embedding list（分批处理，避免 OOM）。"""
        results = []
        uncached_texts = []
        uncached_indices = []
        for i, t in enumerate(texts):
            if not t or not t.strip():
                results.append([0.0] * self.output_dim)
            elif t in self._cache:
                results.append(self._cache[t])
            else:
                results.append(None)
                uncached_texts.append(t)
                uncached_indices.append(i)

        for chunk_start in range(0, len(uncached_texts), chunk_size):
            chunk_texts = uncached_texts[chunk_start:chunk_start + chunk_size]
            chunk_indices = uncached_indices[chunk_start:chunk_start + chunk_size]
            if not chunk_texts:
                continue
            inputs = self.tokenizer(
                chunk_texts, return_tensors='pt', padding=True, truncation=True, max_length=128
            ).to(self.device)
            outputs = self.bert(**inputs)
            attention_mask = inputs['attention_mask']
            token_embeddings = outputs.last_hidden_state
            mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            sum_embeddings = torch.sum(token_embeddings * mask_expanded, 1)
            sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
            mean_emb = sum_embeddings / sum_mask
            reduced = self.projection(mean_emb)
            if normalize:
                reduced = F.normalize(reduced, p=2, dim=1)
            vecs = reduced.cpu().tolist()
            for idx, text, vec in zip(chunk_indices, chunk_texts, vecs):
                self._cache[text] = vec
                results[idx] = vec

        return results

    def embed_dict(self, texts: List[str], normalize: bool = True) -> Dict[str, List[float]]:
        """批量 → {text: embedding} dict."""
        vecs = self.embed_batch(texts, normalize)
        return {t: v for t, v in zip(texts, vecs)}

    def mean_embed(self, texts: List[str], normalize: bool = True) -> List[float]:
        """多个文本的均值 embedding（用于一只有多个板块/题材的股票）。"""
        if not texts:
            return [0.0] * self.output_dim
        vecs = self.embed_batch(texts, normalize)
        n = len(vecs)
        return [sum(vecs[i][j] for i in range(n)) / n for j in range(self.output_dim)]

    def save_cache(self, path: str):
        """保存嵌入缓存到 JSON 文件，避免重启后重新计算。"""
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self._cache, f, ensure_ascii=False)
        logger.info(f"Embedding cache saved to {path} ({len(self._cache)} entries)")

    def load_cache(self, path: str):
        """从 JSON 文件加载嵌入缓存。"""
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                self._cache.update(json.load(f))
            logger.info(f"Embedding cache loaded from {path} ({len(self._cache)} entries)")
