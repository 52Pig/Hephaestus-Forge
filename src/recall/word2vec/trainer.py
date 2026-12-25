"""Skip-gram with negative sampling for the accepted stock corpus."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class Corpus:
    sequences: List[List[str]]
    source_sha256: str
    sentence_count: int
    token_count: int


def load_corpus(path: Path, min_tokens: int = 2) -> Corpus:
    """Load quant_etl's tab-separated sentence format without reprocessing it."""
    digest = hashlib.sha256()
    sequences: List[List[str]] = []
    token_count = 0
    with path.open("rb") as raw:
        for raw_line in raw:
            digest.update(raw_line)
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            if "\t" in line:
                _, stock_text = line.split("\t", 1)
                stocks = [token.strip() for token in stock_text.split(",") if token.strip()]
            else:
                stocks = line.split()
            if len(stocks) < min_tokens:
                continue
            sequences.append(stocks)
            token_count += len(stocks)
    if not sequences:
        raise ValueError(f"No usable sequences found in {path}")
    return Corpus(sequences, digest.hexdigest(), len(sequences), token_count)


def build_vocabulary(corpus: Corpus, min_count: int) -> Tuple[List[str], dict[str, int]]:
    counts: dict[str, int] = {}
    for sequence in corpus.sequences:
        for stock in sequence:
            counts[stock] = counts.get(stock, 0) + 1
    tokens = sorted((stock for stock, count in counts.items() if count >= min_count))
    if len(tokens) < 2:
        raise ValueError("The corpus has fewer than two stocks after min_count filtering")
    return tokens, {stock: index for index, stock in enumerate(tokens)}


def make_pairs(sequences: Iterable[Sequence[str]], vocabulary: dict[str, int], window: int) -> np.ndarray:
    pairs: List[Tuple[int, int]] = []
    for sequence in sequences:
        ids = [vocabulary[stock] for stock in sequence if stock in vocabulary]
        for center_index, center in enumerate(ids):
            start = max(0, center_index - window)
            stop = min(len(ids), center_index + window + 1)
            pairs.extend((center, ids[context_index]) for context_index in range(start, stop) if context_index != center_index)
    if not pairs:
        raise ValueError("No training pairs were generated")
    return np.asarray(pairs, dtype=np.int64)


class SkipGramNegativeSampling(nn.Module):
    def __init__(self, vocabulary_size: int, dimensions: int) -> None:
        super().__init__()
        self.input_embeddings = nn.Embedding(vocabulary_size, dimensions)
        self.output_embeddings = nn.Embedding(vocabulary_size, dimensions)
        bound = 0.5 / dimensions
        nn.init.uniform_(self.input_embeddings.weight, -bound, bound)
        nn.init.zeros_(self.output_embeddings.weight)

    def forward(self, centers: Tensor, contexts: Tensor, negatives: Tensor) -> Tensor:
        center_vectors = self.input_embeddings(centers)
        context_vectors = self.output_embeddings(contexts)
        negative_vectors = self.output_embeddings(negatives)
        positive = torch.sum(center_vectors * context_vectors, dim=1)
        negative = torch.bmm(negative_vectors, center_vectors.unsqueeze(2)).squeeze(2)
        return -(torch.nn.functional.logsigmoid(positive) + torch.sum(torch.nn.functional.logsigmoid(-negative), dim=1))


def train_word2vec(corpus: Corpus, vocabulary: Sequence[str], pairs: np.ndarray, *, dimensions: int,
                   epochs: int, batch_size: int, negative_samples: int, learning_rate: float,
                   window: int, seed: int, device: str,
                   checkpoint_dir: Path | None = None, checkpoint_steps: int = 1000,
                   on_epoch_end: Callable[[dict[str, float]], None] | None = None,
                   on_checkpoint: Callable[[int], None] | None = None) -> tuple[SkipGramNegativeSampling, list[dict[str, float]]]:
    del corpus, window
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    selected_device = torch.device(device)
    counts = np.bincount(pairs[:, 1], minlength=len(vocabulary)).astype(np.float64)
    distribution = torch.tensor(np.power(counts / counts.sum(), 0.75), dtype=torch.float32, device=selected_device)
    model = SkipGramNegativeSampling(len(vocabulary), dimensions).to(selected_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator(device=selected_device).manual_seed(seed)
    history: list[dict[str, float]] = []
    global_step = 0
    for epoch in range(1, epochs + 1):
        order = np.random.permutation(len(pairs))
        total_loss = 0.0
        model.train()
        for start in range(0, len(order), batch_size):
            batch = pairs[order[start : start + batch_size]]
            centers = torch.as_tensor(batch[:, 0], dtype=torch.long, device=selected_device)
            contexts = torch.as_tensor(batch[:, 1], dtype=torch.long, device=selected_device)
            negatives = torch.multinomial(distribution, len(centers) * negative_samples, replacement=True, generator=generator)
            negatives = negatives.reshape(len(centers), negative_samples)
            loss = model(centers, contexts, negatives).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            global_step += 1
            total_loss += float(loss.detach()) * len(centers)
            if checkpoint_dir is not None and checkpoint_steps > 0 and global_step % checkpoint_steps == 0:
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                            "vocabulary": list(vocabulary), "epoch": epoch, "global_step": global_step,
                            "loss": float(loss.detach()), "seed": seed},
                           checkpoint_dir / f"checkpoint_step_{global_step:08d}.pt")
                if on_checkpoint is not None:
                    on_checkpoint(global_step)
        epoch_metrics = {"epoch": float(epoch), "loss": total_loss / len(pairs)}
        if not np.isfinite(epoch_metrics["loss"]):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
        history.append(epoch_metrics)
        if on_epoch_end is not None:
            on_epoch_end(epoch_metrics)
    return model, history


def export_artifacts(output_dir: Path, model: SkipGramNegativeSampling, vocabulary: Sequence[str], corpus: Corpus,
                     pairs: np.ndarray, history: list[dict[str, float]], *, dimensions: int, window: int,
                     min_count: int, negative_samples: int, seed: int, dataset_manifest: Path,
                     dataset_acceptance_status: str, acceptance_override: bool, checkpoint_steps: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    vectors = model.input_embeddings.weight.detach().cpu().numpy().astype(np.float32)
    normalized = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    np.save(output_dir / "stock_vectors.npy", normalized)
    with (output_dir / "stock_vectors.tsv").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{len(vocabulary)}\t{dimensions}\n")
        for stock, vector in zip(vocabulary, normalized):
            handle.write(stock + "\t" + " ".join(f"{value:.8g}" for value in vector) + "\n")
    torch.save({"state_dict": model.state_dict(), "vocabulary": list(vocabulary)}, output_dir / "checkpoint.pt")
    (output_dir / "vocabulary.json").write_text(json.dumps(list(vocabulary), ensure_ascii=False, indent=2), encoding="utf-8")
    metadata = {"model_family": "word2vec_skipgram_negative_sampling", "model_version": "word2vec-1",
                "dataset_manifest": str(dataset_manifest), "dataset_fingerprint": corpus.source_sha256,
                "dataset_acceptance_status": dataset_acceptance_status, "acceptance_override": acceptance_override,
                "sentence_count": corpus.sentence_count, "token_count": corpus.token_count, "pair_count": int(len(pairs)),
                "vocabulary_size": len(vocabulary), "dimensions": dimensions, "window": window, "min_count": min_count,
                "negative_samples": negative_samples, "seed": seed, "history": history, "vector_file": "stock_vectors.tsv",
                "checkpoint_steps": checkpoint_steps,
                "vector_format": "first line is <vocabulary_size>\\t<dimensions>, then stock\\tspace-separated normalized vector"}
    (output_dir / "release_manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def validate_artifacts(output_dir: Path) -> dict[str, int]:
    """Validate the vector files that Atropos will consume."""
    manifest = json.loads((output_dir / "release_manifest.json").read_text(encoding="utf-8"))
    vectors = np.load(output_dir / "stock_vectors.npy")
    vocabulary = json.loads((output_dir / "vocabulary.json").read_text(encoding="utf-8"))
    if vectors.shape != (manifest["vocabulary_size"], manifest["dimensions"]):
        raise ValueError(f"Unexpected NumPy vector shape: {vectors.shape}")
    if len(vocabulary) != vectors.shape[0] or not np.isfinite(vectors).all():
        raise ValueError("Vocabulary and vector matrix are inconsistent or non-finite")
    lines = (output_dir / "stock_vectors.tsv").read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != f"{vectors.shape[0]}\t{vectors.shape[1]}" or len(lines) != len(vocabulary) + 1:
        raise ValueError("TSV header or row count does not match exported vectors")
    return {"vocabulary_size": int(vectors.shape[0]), "dimensions": int(vectors.shape[1])}
