"""Generate text_meta.json and update meta.pkl from existing data."""
import sys, os, json, pickle, csv
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.recall.models.text_embedding.text_embedder import TextEmbedder

# Load stock info
with open("D:/tool/dataset/source_data/source_data/stock_base_info.json", "r", encoding="utf-8") as f:
    stock_info = json.load(f)
print(f"Stock info: {len(stock_info)}")

# Load KPL themes
kpl_themes = defaultdict(list)
kpl_level1 = defaultdict(set)
with open("D:/tool/dataset/kpl_all_sector_stocks_details.csv", "r", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        c = row.get("股票代码", "").strip()
        t = row.get("题材名称", "").strip()
        l1 = row.get("第一层级", "").strip()
        if c and t: kpl_themes[c].append(t)
        if c and l1: kpl_level1[c].add(l1)

# Collect unique texts
all_texts = {"stock_name": set(), "qmt_sector": set(), "sw_sector": set(),
             "csrc_sector": set(), "kpl_theme": set(), "level1": set()}
for code, info in stock_info.items():
    if isinstance(info, dict):
        name = info.get("name", "")
        if name: all_texts["stock_name"].add(name)
        for s in info.get("xt_bk", []):
            if s.startswith("SW"): all_texts["sw_sector"].add(s)
            elif s.startswith("CSRC"): all_texts["csrc_sector"].add(s)
            else: all_texts["qmt_sector"].add(s)
for themes in kpl_themes.values():
    for t in themes: all_texts["kpl_theme"].add(t)
for cats in kpl_level1.values():
    for c in cats: all_texts["level1"].add(c)

# Build vocabularies
vocabs = {}; vocab_sizes = {}
for key in all_texts:
    sorted_texts = sorted(all_texts[key])
    vocabs[key] = {t: i+1 for i, t in enumerate(sorted_texts)}
    vocab_sizes[key] = len(sorted_texts) + 1
    print(f"{key}: {len(sorted_texts)}")

# BERT embeddings
model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_cache", "bert-base-multilingual-cased")
emb = TextEmbedder(model_path=model_dir)
print("BERT loaded")

bert_weights = {}
for key in vocabs:
    if len(vocabs[key]) == 0: continue
    texts = sorted(vocabs[key], key=lambda t: vocabs[key][t])
    print(f"Embedding {len(texts)} texts for {key}...")
    vecs = emb.embed_raw_batch(texts, chunk_size=32)
    matrix = np.zeros((len(texts)+1, 768), dtype=np.float32)
    for i, vec in enumerate(vecs):
        matrix[i+1] = np.array(vec, dtype=np.float32)
    bert_weights[key] = matrix.tolist()
    print(f"  done: {matrix.shape}")

# Save text_meta.json
text_meta = {"text_vocab_sizes": vocab_sizes, "text_bert_weights": bert_weights}
out_meta = "D:/tool/dataset/source_data/train_data/text_meta.json"
with open(out_meta, "w", encoding="utf-8") as f:
    json.dump(text_meta, f, ensure_ascii=False)
print(f"Saved {out_meta}")

# Update meta.pkl
meta_path = "D:/tool/dataset/source_data/train_data_binary_cache/meta.pkl"
with open(meta_path, "rb") as f:
    meta = pickle.load(f)
meta["text_vocab_sizes"] = vocab_sizes
meta["text_bert_weights"] = bert_weights
with open(meta_path, "wb") as f:
    pickle.dump(meta, f)
print("meta.pkl updated")
