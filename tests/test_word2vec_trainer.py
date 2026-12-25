from pathlib import Path

from src.recall.word2vec.trainer import build_vocabulary, load_corpus, make_pairs, validate_artifacts


def test_word2vec_loader_ignores_short_sequences_and_builds_pairs(tmp_path: Path):
    corpus_path = tmp_path / "word2vec_corpus.txt"
    corpus_path.write_text("day_a\tAAA,BBB\nshort\tAAA\n day_b\tBBB,CCC,AAA\n", encoding="utf-8")
    corpus = load_corpus(corpus_path)
    vocabulary, mapping = build_vocabulary(corpus, min_count=1)
    pairs = make_pairs(corpus.sequences, mapping, window=1)
    assert corpus.sentence_count == 2
    assert corpus.token_count == 5
    assert vocabulary == ["AAA", "BBB", "CCC"]
    assert len(pairs) == 6
