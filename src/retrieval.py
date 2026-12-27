
"""Retrieve MHQA articles with BM25 or MiniLM and rank each PMID by its best passage."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import bm25s
import numpy as np
import pandas as pd
import Stemmer

from . import config
from .data import CORPORA, KB_DIR, select_corpus

EMBEDDINGS_DIR = getattr(config, "EMBEDDINGS_DIR", config.PROCESSED_DIR.parent / "embeddings")


def tokenize_bm25(texts: list[str]) -> list[list[str]]:
    """Apply identical lexical preprocessing to questions and passages."""
    return bm25s.tokenize(
        texts,
        lower=True,
        token_pattern=r"(?u)\b\w+\b",  # Keep single characters such as "6".
        stopwords="en_plus",
        stemmer=Stemmer.Stemmer("english"),
        return_ids=False,
        show_progress=False,
    )


def build_bm25(passages: pd.DataFrame) -> bm25s.BM25:
    """Build one index per corpus so IDF and mean passage length match it."""
    index = bm25s.BM25(method="lucene", k1=1.5, b=0.75)
    index.index(tokenize_bm25(passages.text.tolist()), show_progress=False)
    return index


def rank_articles(passages, scores, source_pmid: str, retriever: str) -> dict:
    """Return the source and the top five distinct PMIDs for one question."""
    if retriever not in {"bm25", "minilm"}:
        raise ValueError("Expected 'bm25' or 'minilm'.")
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(passages),) or not np.isfinite(scores).all():
        raise ValueError("Provide one finite score per passage, in passage order.")

    # For equal scores, rank PMIDs numerically and prefer earlier chunks.
    ranked = passages[["pmid", "chunk_id", "position"]].copy()
    ranked["score"] = scores
    ranked["pmid_number"] = ranked.pmid.astype("int64")
    ranked = ranked.sort_values(
        ["score", "pmid_number", "position"], ascending=[False, True, True]
    ).drop_duplicates("pmid").reset_index(drop=True)

    # Keep the source details even if BM25 finds no matching terms.
    source = ranked.loc[ranked.pmid == source_pmid]
    if source.empty:
        raise ValueError(f"Source PMID {source_pmid} is missing from this corpus.")
    best = source.iloc[0]
    # Zero and negative cosines remain valid for MiniLM.
    if retriever == "bm25":
        ranked = ranked[ranked.score > 0]

    rank = int(best.name) + 1 if best.name in ranked.index else None
    result = {
        "source_pmid": source_pmid,
        "source_score": float(best.score),
        "source_chunk_id": best.chunk_id,
        "source_rank": rank,
        "reciprocal_rank": 1 / rank if rank else 0.0,
    }
    for k in (1, 3, 5):
        result[f"recall_at_{k}"] = int(rank is not None and rank <= k)

    # Leave unused slots empty when fewer than five articles match.
    for i in range(5):
        hit = ranked.iloc[i] if i < len(ranked) else None
        for field in ("pmid", "score", "chunk_id"):
            result[f"top_{i+1}_{field}"] = hit[field] if hit is not None else None
    return result


def _result(q, selected, scores, corpus, retriever):
    """Keep the same output schema for lexical and dense retrieval."""
    return {
        "qid": q.qid, "split": q.split, "corpus": corpus, "retriever": retriever,
        **rank_articles(selected, scores, q.pmid, retriever),
    }


def _results_frame(rows):
    results = pd.DataFrame(rows)
    results["source_rank"] = results.source_rank.astype("Int64")
    return results


def _check_questions(questions):
    if questions.empty or questions.split.nunique() != 1 or not questions.qid.is_unique:
        raise ValueError("Provide one non-empty split with unique question IDs.")
    if not (questions.clean & questions.eligible).all():
        raise ValueError("Call load_questions() to exclude flagged or ineligible rows.")


def run_bm25(questions, articles, passages, corpus: str) -> pd.DataFrame:
    """Run a single corpus and split. Only the question text enters the query."""
    _check_questions(questions)
    _, selected = select_corpus(articles, passages, corpus)
    index = build_bm25(selected)
    queries = tokenize_bm25(questions.question.tolist())
    rows = []
    for q, tokens in zip(questions.itertuples(), queries):
        # Score every chunk before grouping. Several top chunks can share a PMID.
        scores = index.get_scores(tokens) if tokens else np.zeros(len(selected))
        rows.append(_result(q, selected, scores, corpus, "bm25"))

    results = _results_frame(rows)
    misses = results.source_rank.isna().sum()
    print(f"{corpus} · BM25 sources with zero score: {misses}/{len(results)}")
    return results


@lru_cache(maxsize=1)
def load_minilm(model_id: str, revision: str, device=None):
    """Reuse the same encoder for passages and questions in this session."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_id, revision=revision, device=device)


def _unit_vectors(x, rows):
    """Cosine similarity equals the dot product for unit vectors."""
    return (
        x.shape == (rows, 384)
        and x.dtype == np.float32
        and np.allclose(np.linalg.norm(x, axis=1), 1.0, atol=1e-5, rtol=0)
    )


def _encode(texts, settings, batch_size, device, progress=False):
    model = load_minilm(settings["model"], settings["revision"], device)
    if model.max_seq_length < settings["max_tokens"]:
        raise ValueError("The encoder would truncate passages from notebook 02.")

    # Use the original text. Stemming and stopword removal are specific to BM25.
    vectors = model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=progress,
    ).astype(np.float32, copy=False)
    if not _unit_vectors(vectors, len(texts)):
        raise ValueError("Expected one normalized 384-dimensional vector per input.")
    return vectors


def _passage_hash(passages):
    """Hash ordered ID/text pairs so a changed or moved passage invalidates the cache."""
    digest = hashlib.sha256()
    for pair in zip(passages.chunk_id, passages.text):
        digest.update(json.dumps(pair, ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def encode_passages(passages, *, cache_dir=None, batch_size=32, device=None):
    """Load or build the full passage matrix in the row order of notebook 02."""
    settings = json.loads((KB_DIR / "settings.json").read_text(encoding="utf-8"))
    folder = Path(cache_dir) if cache_dir is not None else EMBEDDINGS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    array_path = folder / "minilm_passages.npy"
    meta_path = folder / "minilm_passages.json"
    expected = {
        "model": settings["model"],
        "revision": settings["revision"],
        "passages_sha256": _passage_hash(passages),
        "rows": len(passages),
        "dimensions": 384,
        "normalized": True,
    }

    if array_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta == expected:
                vectors = np.load(array_path, allow_pickle=False)
                if _unit_vectors(vectors, len(passages)):
                    return vectors
        except (OSError, ValueError, EOFError):
            pass  # Rebuild an incomplete or unreadable cache.

    vectors = _encode(passages.text.tolist(), settings, batch_size, device, progress=True)
    # Publish metadata last so an interrupted write cannot validate a partial matrix.
    meta_path.unlink(missing_ok=True)
    np.save(array_path, vectors, allow_pickle=False)
    meta_path.write_text(json.dumps(expected, indent=2), encoding="utf-8")
    return vectors


def encode_queries(questions, *, batch_size=32, device=None):
    """Encode only question text, without options, source IDs or answer labels."""
    _check_questions(questions)
    settings = json.loads((KB_DIR / "settings.json").read_text(encoding="utf-8"))
    return _encode(questions.question.tolist(), settings, batch_size, device)


def run_minilm(questions, articles, passages, *, batch_size=64, cache_dir=None,
               encode_batch_size=32, device=None) -> pd.DataFrame:
    """Rank the same questions in all three corpora using exact cosine similarity."""
    _check_questions(questions)
    if batch_size < 1 or encode_batch_size < 1:
        raise ValueError("Batch sizes must be positive.")
    passages = passages.reset_index(drop=True)  # Matrix row i corresponds to passage i.
    subsets = {s: select_corpus(articles, passages, s)[1] for s in CORPORA}
    docs = encode_passages(passages, cache_dir=cache_dir, batch_size=encode_batch_size, device=device)
    queries = encode_queries(questions, batch_size=encode_batch_size, device=device)

    rows = []
    for start in range(0, len(questions), batch_size):
        stop = start + batch_size
        # Compute each cosine once. Slice the scores using the original passage indices.
        scores = queries[start:stop] @ docs.T
        for q, all_scores in zip(questions.iloc[start:stop].itertuples(), scores):
            for corpus, selected in subsets.items():
                rows.append(_result(q, selected, all_scores[selected.index], corpus, "minilm"))

    return _results_frame(rows)


def save_rankings(results: pd.DataFrame, path: Path) -> None:
    """Save ranks and winning chunks. Compare scores only within the same query and index."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(path, index=False, na_rep="")


