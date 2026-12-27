"""Summarize MHQA retrieval and bootstrap six paired differences in source Recall@5."""

import numpy as np
import pandas as pd

from .config import SEED
from .data import CORPORA

RETRIEVERS = ("bm25", "minilm")
N_BOOTSTRAP = 10_000


def _prepare_results(results, questions):
    """Match every question to one ranking per retriever and corpus."""
    metadata = questions[["qid", "split", "pmid", "topic", "type"]]
    if metadata.isna().any().any() or metadata.split.nunique() != 1 or not metadata.qid.is_unique:
        raise ValueError("Provide complete, unique questions from a single split.")

    keys = ["qid", "retriever", "corpus"]
    expected = pd.MultiIndex.from_product([metadata.qid, RETRIEVERS, CORPORA], names=keys)
    actual = pd.MultiIndex.from_frame(results[keys])
    if not actual.is_unique or len(actual) != len(expected) or not expected.isin(actual).all():
        raise ValueError("Each QID must appear exactly once in each of the six conditions.")

    data = results.merge(metadata, on=["qid", "split"], how="left", validate="many_to_one")
    if data.pmid.isna().any() or not data.pmid.astype(str).equals(data.source_pmid.astype(str)):
        raise ValueError("The split or source PMID does not match the questions.")

    # Adding articles cannot improve MiniLM ranks when embeddings and tie-breaks are fixed.
    dense = data.loc[data.retriever == "minilm"]
    ranks = dense.pivot(index="qid", columns="corpus", values="source_rank")[list(CORPORA)]
    invalid = ranks.isna().any(axis=1) | ranks.lt(1).any(axis=1)
    improved = (ranks.medium < ranks.small) | (ranks.large < ranks.medium)
    if (invalid | improved).any():
        bad_qids = ranks.index[invalid | improved].tolist()
        raise ValueError(f"Invalid or improving MiniLM source ranks for QIDs {bad_qids}.")

    data["corpus"] = pd.Categorical(data.corpus, categories=CORPORA, ordered=True)
    return data


def compute_metrics(data, group=None):
    """Average question-level hits and reciprocal ranks, optionally within one group."""
    if group not in (None, "topic", "type"):
        raise ValueError("Group by 'topic' or 'type' separately.")
    keys = ["corpus", "retriever"] + ([group] if group else [])
    return data.groupby(keys, observed=True, as_index=False).agg(
        n=("qid", "size"),
        recall_at_1=("recall_at_1", "mean"),
        recall_at_3=("recall_at_3", "mean"),
        recall_at_5=("recall_at_5", "mean"),
        mrr=("reciprocal_rank", "mean"),
    )


def paired_bootstrap(data):
    """Estimate paired Recall@5 differences and 95% percentile CIs in percentage points."""
    # Align by QID before subtracting. Questions sharing a PMID remain separate.
    hits = data.pivot(index="qid", columns=["retriever", "corpus"], values="recall_at_5")
    if not hits.isin([0, 1]).all().all():
        raise ValueError("Recall@5 must be a binary hit for each question and condition.")
    hits = hits.sort_index().astype(float)
    bm, mini = hits["bm25"], hits["minilm"]
    bm_change = bm.large - bm.small
    mini_change = mini.large - mini.small

    contrasts = {
        f"MiniLM - BM25 ({corpus.title()})": mini[corpus] - bm[corpus]
        for corpus in CORPORA
    }
    contrasts["Large - Small (BM25)"] = bm_change
    contrasts["Large - Small (MiniLM)"] = mini_change
    contrasts["(Large - Small) MiniLM - (Large - Small) BM25"] = mini_change - bm_change
    differences = pd.DataFrame(contrasts).to_numpy() * 100

    # Resample whole rows so each draw uses the same QIDs for all six contrasts.
    rng = np.random.default_rng(SEED)
    n = len(differences)
    draws = np.empty((N_BOOTSTRAP, len(contrasts)))
    for start in range(0, N_BOOTSTRAP, 200):
        batch = draws[start:start + 200]
        indices = rng.integers(0, n, size=(len(batch), n))
        batch[:] = differences[indices].mean(axis=1)

    lower, upper = np.percentile(draws, [2.5, 97.5], axis=0)
    return pd.DataFrame({
        "comparison": list(contrasts),
        "delta_pp": differences.mean(axis=0),
        "ci_low_pp": lower,
        "ci_high_pp": upper,
    })


def evaluate_retrieval(results: pd.DataFrame, questions: pd.DataFrame) -> dict:
    """Validate one split and return the four tables for notebook 03."""
    data = _prepare_results(results, questions)
    return {
        "overall": compute_metrics(data),
        "recall_at_5_differences": paired_bootstrap(data),
        "by_topic": compute_metrics(data, "topic"),
        "by_type": compute_metrics(data, "type"),
    }
