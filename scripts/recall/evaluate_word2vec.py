"""Run intrinsic quality checks for exported Word2Vec stock vectors."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.recall.word2vec.trainer import load_corpus, make_pairs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("output/recall/word2vec"))
    parser.add_argument("--dataset-dir", type=Path, default=Path(r"D:\tool\pycharm_workspace\quant_etl\output\word2vec_dataset\2000_2025"))
    parser.add_argument("--sample-size", type=int, default=100000)
    parser.add_argument("--negative-samples", type=int, default=19)
    parser.add_argument("--seed", type=int, default=20251225)
    return parser.parse_args()


def load_vectors(model_dir: Path) -> tuple[list[str], np.ndarray]:
    vocabulary = json.loads((model_dir / "vocabulary.json").read_text(encoding="utf-8"))
    vectors = np.load(model_dir / "stock_vectors.npy").astype(np.float32)
    if vectors.shape[0] != len(vocabulary):
        raise ValueError("vocabulary.json and stock_vectors.npy have different row counts")
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return vocabulary, vectors


def main() -> None:
    args = parse_args()
    vocabulary, vectors = load_vectors(args.model_dir)
    corpus = load_corpus(args.dataset_dir / "word2vec_corpus.txt")
    mapping = {stock: index for index, stock in enumerate(vocabulary)}
    pairs = make_pairs(corpus.sequences, mapping, window=5)
    rng = np.random.default_rng(args.seed)
    selected = pairs[rng.choice(len(pairs), size=min(args.sample_size, len(pairs)), replace=False)]
    ranks: list[int] = []
    positive_scores: list[float] = []
    negative_scores: list[float] = []
    for center, context in selected:
        negatives = rng.integers(0, len(vocabulary), size=args.negative_samples)
        candidates = np.concatenate(([context], negatives))
        scores = vectors[candidates] @ vectors[center]
        positive_scores.append(float(scores[0]))
        negative_scores.extend(float(value) for value in scores[1:])
        ranks.append(1 + int(np.sum(scores[1:] >= scores[0])))
    ranks_array = np.asarray(ranks)
    nearest = vectors @ vectors.T
    np.fill_diagonal(nearest, -np.inf)
    sample_indices = np.unique(selected[:, 0])[:20]
    neighbor_rows = []
    for index in sample_indices:
        neighbors = np.argpartition(-nearest[index], 10)[:10]
        neighbors = neighbors[np.argsort(-nearest[index, neighbors])]
        neighbor_rows.append({"stock": vocabulary[int(index)], "neighbors": [
            {"stock": vocabulary[int(neighbor)], "cosine": float(nearest[index, neighbor])} for neighbor in neighbors
        ]})
    report = {
        "model_dir": str(args.model_dir), "dataset_dir": str(args.dataset_dir),
        "vocabulary_size": len(vocabulary), "vector_dimensions": int(vectors.shape[1]),
        "corpus_sentence_count": corpus.sentence_count, "corpus_token_count": corpus.token_count,
        "pair_count": int(len(pairs)), "evaluated_pair_count": int(len(selected)),
        "vector_norm_min": float(np.linalg.norm(vectors, axis=1).min()),
        "vector_norm_max": float(np.linalg.norm(vectors, axis=1).max()),
        "positive_cosine_mean": float(np.mean(positive_scores)), "negative_cosine_mean": float(np.mean(negative_scores)),
        "mean_reciprocal_rank": float(np.mean(1.0 / ranks_array)),
        "recall_at_1": float(np.mean(ranks_array <= 1)), "recall_at_5": float(np.mean(ranks_array <= 5)),
        "recall_at_10": float(np.mean(ranks_array <= 10)), "candidate_count": args.negative_samples + 1,
        "evaluation_type": "in-sample intrinsic co-occurrence ranking. It is not an out-of-sample recall or trading result.",
        "nearest_neighbors": neighbor_rows,
    }
    (args.model_dir / "evaluation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.model_dir / "nearest_neighbors.tsv").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("stock\tneighbor\tcosine\n")
        for row in neighbor_rows:
            for neighbor in row["neighbors"]:
                handle.write(f"{row['stock']}\t{neighbor['stock']}\t{neighbor['cosine']:.8f}\n")
    keys = ("vocabulary_size", "evaluated_pair_count", "positive_cosine_mean", "negative_cosine_mean",
            "mean_reciprocal_rank", "recall_at_1", "recall_at_5", "recall_at_10")
    print(json.dumps({key: report[key] for key in keys}, ensure_ascii=False))


if __name__ == "__main__":
    main()
