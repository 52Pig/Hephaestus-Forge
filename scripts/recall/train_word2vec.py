"""Train the Forge Word2Vec recall model from an accepted quant_etl corpus."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.recall.word2vec.trainer import build_vocabulary, export_artifacts, load_corpus, make_pairs, train_word2vec, validate_artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path(r"D:\tool\pycharm_workspace\quant_etl\output\word2vec_dataset\2000_2025"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/recall/word2vec"))
    parser.add_argument("--dimensions", type=int, default=64)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--negative-samples", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--checkpoint-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20251225)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-unaccepted", action="store_true", help="Allow a manifest without acceptance_status=accepted")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("forge.word2vec")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(args.output_dir / "training.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(logging.StreamHandler())
    manifest_path = args.dataset_dir / "manifest.json"
    corpus_path = args.dataset_dir / "word2vec_corpus.txt"
    if not manifest_path.exists() or not corpus_path.exists():
        raise FileNotFoundError("dataset-dir must contain manifest.json and word2vec_corpus.txt")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("acceptance_status") != "accepted" and not args.allow_unaccepted:
        logger.error("dataset rejected because acceptance_status is not accepted")
        raise ValueError("Dataset manifest is not marked accepted. Re-run with --allow-unaccepted only after dataset review.")
    logger.info("starting Word2Vec training dataset=%s output=%s", args.dataset_dir, args.output_dir)
    try:
        corpus = load_corpus(corpus_path)
        vocabulary, mapping = build_vocabulary(corpus, args.min_count)
        pairs = make_pairs(corpus.sequences, mapping, args.window)
        logger.info("loaded sentences=%d tokens=%d vocabulary=%d pairs=%d", corpus.sentence_count, corpus.token_count, len(vocabulary), len(pairs))
        model, history = train_word2vec(corpus, vocabulary, pairs, dimensions=args.dimensions, epochs=args.epochs,
                                        batch_size=args.batch_size, negative_samples=args.negative_samples,
                                        learning_rate=args.learning_rate, window=args.window, seed=args.seed, device=args.device,
                                        checkpoint_dir=args.output_dir / "checkpoints", checkpoint_steps=args.checkpoint_steps,
                                        on_epoch_end=lambda metrics: logger.info("epoch=%d loss=%.8f", int(metrics["epoch"]), metrics["loss"]),
                                        on_checkpoint=lambda step: logger.info("checkpoint saved global_step=%d", step))
        export_artifacts(args.output_dir, model, vocabulary, corpus, pairs, history, dimensions=args.dimensions,
                         window=args.window, min_count=args.min_count, negative_samples=args.negative_samples,
                         seed=args.seed, dataset_manifest=manifest_path,
                         dataset_acceptance_status=str(manifest.get("acceptance_status", "missing")),
                         acceptance_override=args.allow_unaccepted, checkpoint_steps=args.checkpoint_steps)
        validation = validate_artifacts(args.output_dir)
        logger.info("validation passed vocabulary=%d dimensions=%d", validation["vocabulary_size"], validation["dimensions"])
    except Exception:
        logger.exception("training failed")
        raise
    print(json.dumps({"output_dir": str(args.output_dir), "vocabulary_size": len(vocabulary), "pair_count": len(pairs),
                      "final_loss": history[-1]["loss"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
