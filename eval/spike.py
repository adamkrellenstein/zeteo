#!/usr/bin/env python3
"""Model spike: evaluate BGE-M3 on the test corpus.

Measures:
- tokens/sec throughput
- token/char ratio per language/file
- truncation rates at various chunk sizes
- NFC vs NFD sensitivity for Greek
- ColBERT token-level vectors quality

Usage:
    uv run python eval/spike.py [--corpus-dir PATH] [--max-chunks N]
"""

from __future__ import annotations

import json
import time
import unicodedata
from pathlib import Path

import click
import numpy as np

CORPUS_DIR = Path("/Users/adam/Documents/work/reading/reference-works")
TEST_FILES = [
    "kant.critique-of-pure-reason.txt",
    "schelling.system-of-transcendental-idealism.txt",
    "spengler.the-decline-of-the-west.txt",
    "wittgenstein.collected-works.txt",
]

CHUNK_SIZES = [128, 256, 384, 512, 768, 1024]


def load_corpus(corpus_dir: Path) -> dict[str, str]:
    corpus = {}
    for name in TEST_FILES:
        p = corpus_dir / name
        if p.exists():
            corpus[name] = p.read_text(encoding="utf-8")
            print(f"  Loaded {name}: {len(corpus[name]):,} chars, {corpus[name].count(chr(10)):,} lines")
        else:
            print(f"  SKIP {name}: not found")
    return corpus


def make_chunks(text: str, tokenizer, chunk_size: int, overlap: int = 64) -> list[str]:
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if hasattr(tokens, "ids"):
        token_ids = tokens.ids
    else:
        token_ids = tokens
    chunks = []
    start = 0
    while start < len(token_ids):
        end = min(start + chunk_size, len(token_ids))
        chunk_ids = token_ids[start:end]
        chunk_text = tokenizer.decode(chunk_ids, skip_special_tokens=True)
        chunks.append(chunk_text)
        start += chunk_size - overlap
    return chunks


def measure_tokenization(corpus: dict[str, str], tokenizer) -> dict:
    results = {}
    for name, text in corpus.items():
        enc = tokenizer.encode(text, add_special_tokens=False)
        tok_count = len(enc.ids) if hasattr(enc, "ids") else len(enc)
        ratio = tok_count / len(text) if text else 0

        truncation = {}
        chunks_512 = make_chunks(text, tokenizer, 512, overlap=0)
        for max_len in CHUNK_SIZES:
            truncated = sum(
                1 for c in chunks_512
                if len(getattr(tokenizer.encode(c, add_special_tokens=False), "ids",
                               tokenizer.encode(c, add_special_tokens=False))) > max_len
            )
            truncation[max_len] = truncated / len(chunks_512) if chunks_512 else 0

        results[name] = {
            "chars": len(text),
            "tokens": tok_count,
            "token_char_ratio": round(ratio, 4),
            "truncation_rates": {k: round(v, 4) for k, v in truncation.items()},
        }
    return results


def test_nfc_nfd_sensitivity(tokenizer, model) -> dict:
    greek_samples = [
        "φύσις καὶ τέχνη",
        "ἡ ψυχὴ τὰ ὄντα πώς ἐστι πάντα",
        "τὸ τί ἦν εἶναι",
        "ἐνέργεια κατ᾽ ἀρετήν",
    ]
    results = {}
    for text in greek_samples:
        nfc = unicodedata.normalize("NFC", text)
        nfd = unicodedata.normalize("NFD", text)

        nfc_enc = tokenizer.encode(nfc, add_special_tokens=False)
        nfd_enc = tokenizer.encode(nfd, add_special_tokens=False)
        nfc_tok = len(nfc_enc.ids) if hasattr(nfc_enc, "ids") else len(nfc_enc)
        nfd_tok = len(nfd_enc.ids) if hasattr(nfd_enc, "ids") else len(nfd_enc)
        tokens_match = nfc_tok == nfd_tok

        nfc_emb = model.encode(nfc, normalize_embeddings=True)
        nfd_emb = model.encode(nfd, normalize_embeddings=True)
        cos_sim = float(np.dot(nfc_emb, nfd_emb))

        results[text] = {
            "nfc_tokens": nfc_tok,
            "nfd_tokens": nfd_tok,
            "tokens_match": tokens_match,
            "embedding_cosine": round(cos_sim, 6),
        }
    return results


@click.command()
@click.option("--corpus-dir", type=click.Path(exists=True), default=str(CORPUS_DIR))
@click.option("--max-chunks", default=50, help="Max chunks per file for throughput test")
def main(corpus_dir: str, max_chunks: int):
    """Run model spike evaluation."""
    from sentence_transformers import SentenceTransformer

    corpus_path = Path(corpus_dir)

    print("=" * 70)
    print("ZETEO MODEL SPIKE")
    print("=" * 70)

    print("\n--- Loading corpus ---")
    corpus = load_corpus(corpus_path)
    if not corpus:
        print("No corpus files found!")
        return

    print("\n--- Loading BGE-M3 via sentence-transformers ---")
    model = SentenceTransformer("BAAI/bge-m3")
    tokenizer = model.tokenizer
    dim = model.get_sentence_embedding_dimension()
    print(f"  Dense dim: {dim}")

    # Tokenization analysis
    print("\n--- Tokenization analysis ---")
    tok_results = measure_tokenization(corpus, tokenizer)
    for name, info in tok_results.items():
        print(f"\n  {name}:")
        print(f"    chars={info['chars']:,}  tokens={info['tokens']:,}  ratio={info['token_char_ratio']}")
        print(f"    truncation @ chunk sizes: {info['truncation_rates']}")

    # NFC/NFD
    print("\n--- NFC vs NFD sensitivity (Greek) ---")
    nfc_nfd = test_nfc_nfd_sensitivity(tokenizer, model)
    for text, info in nfc_nfd.items():
        print(f"  '{text}':")
        print(f"    NFC tokens={info['nfc_tokens']}  NFD tokens={info['nfd_tokens']}  match={info['tokens_match']}  cos={info['embedding_cosine']}")

    # Throughput
    print("\n--- Throughput: BGE-M3 dense ---")
    all_chunks = []
    for name, text in corpus.items():
        chunks = make_chunks(text, tokenizer, 512, overlap=64)[:max_chunks]
        all_chunks.extend(chunks)
        print(f"  {name}: {len(chunks)} chunks")

    sample = all_chunks[:max_chunks]
    t0 = time.perf_counter()
    model.encode(sample, batch_size=16, normalize_embeddings=True)
    t1 = time.perf_counter()
    approx_tokens = sum(
        len(getattr(tokenizer.encode(t, add_special_tokens=False), "ids",
                     tokenizer.encode(t, add_special_tokens=False)))
        for t in sample
    )
    print(f"  {len(sample)} chunks, {approx_tokens:,} tokens in {t1 - t0:.2f}s")
    print(f"  {approx_tokens / (t1 - t0):.0f} tokens/sec")

    # ColBERT token vectors
    print("\n--- ColBERT token vectors (via last_hidden_state) ---")
    from zeteo.embed import get_colbert_vecs

    test_texts = sample[:3]
    colbert_vecs = get_colbert_vecs(test_texts)
    for i, vecs in enumerate(colbert_vecs):
        print(f"  Text {i}: {vecs.shape[0]} tokens x {vecs.shape[1]} dims")

    # Gold set
    print("\n--- Loading gold.jsonl ---")
    gold_path = Path(__file__).parent / "gold.jsonl"
    gold = []
    if gold_path.exists():
        for line in gold_path.read_text().strip().split("\n"):
            gold.append(json.loads(line))
        print(f"  Loaded {len(gold)} evaluation pairs")

    # Summary
    print("\n" + "=" * 70)
    print("SPIKE SUMMARY")
    print("=" * 70)
    print(f"\nCorpus: {len(corpus)} files, {sum(len(t) for t in corpus.values()):,} total chars")
    print(f"BGE-M3 dense dim: {dim}")
    print(f"ColBERT token dim: {colbert_vecs[0].shape[1]}")

    avg_ratio = np.mean([r["token_char_ratio"] for r in tok_results.values()])
    print(f"Avg token/char ratio: {avg_ratio:.4f}")

    nfc_issues = sum(1 for v in nfc_nfd.values() if not v["tokens_match"])
    print(f"NFC/NFD token mismatches: {nfc_issues}/{len(nfc_nfd)} (always normalize to NFC)")

    avg_cosine = np.mean([v["embedding_cosine"] for v in nfc_nfd.values()])
    print(f"Avg NFC/NFD embedding cosine: {avg_cosine:.4f}")

    print(f"\nDense throughput: {approx_tokens / (t1 - t0):.0f} tokens/sec")


if __name__ == "__main__":
    main()
