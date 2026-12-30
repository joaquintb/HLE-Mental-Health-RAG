"""Evaluate retrieval and generation with paired question-level bootstrap intervals."""

import numpy as np
import pandas as pd

from .config import SEED
from .data import CORPORA

RETRIEVERS = ("bm25", "minilm")
N_BOOTSTRAP = 10_000


# Shared inference

def _paired_intervals(contrasts):
    """Resample aligned QID differences and report percentile limits in percentage points."""
    differences = pd.DataFrame(contrasts).sort_index().to_numpy(dtype=float) * 100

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


# Retrieval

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

    # An unranked BM25 source counts as a miss, including in the MRR denominator.
    rank = data.source_rank.astype(float)
    if (rank.dropna() < 1).any() or not np.allclose(data.reciprocal_rank, (1 / rank).fillna(0)):
        raise ValueError("Invalid source rank or reciprocal rank.")
    for cutoff in (1, 3, 5):
        if not np.array_equal(data[f"recall_at_{cutoff}"], rank.le(cutoff)):
            raise ValueError(f"Recall@{cutoff} disagrees with source rank.")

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


def paired_bootstrap(data, k=5):
    """Estimate paired Recall@k differences and 95% percentile CIs in percentage points."""
    # Align by QID before subtracting. Questions sharing a PMID remain separate.
    hits = data.pivot(index="qid", columns=["retriever", "corpus"], values=f"recall_at_{k}")

    if not hits.isin([0, 1]).all().all():
        raise ValueError(f"Recall@{k} must be a binary hit for each question and condition.")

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

    return _paired_intervals(contrasts)


def evaluate_retrieval(results: pd.DataFrame, questions: pd.DataFrame) -> dict:
    """Validate one split and return the four tables used in 03 and 05."""
    data = _prepare_results(results, questions)
    return {
        "overall": compute_metrics(data),
        "recall_at_3_differences": paired_bootstrap(data, k=3),
        "recall_at_5_differences": paired_bootstrap(data, k=5),
        "by_topic": compute_metrics(data, "topic"),
        "by_type": compute_metrics(data, "type"),
    }


# Generation

RAG_SYSTEMS = ("BM25 Small", "BM25 Large", "MiniLM Small", "MiniLM Large")
SYSTEMS = ("Baseline", "Oracle", *RAG_SYSTEMS)
LABELS = {
    ("baseline", ""): "Baseline", ("oracle", ""): "Oracle",
    ("bm25", "small"): "BM25 Small", ("bm25", "large"): "BM25 Large",
    ("minilm", "small"): "MiniLM Small", ("minilm", "large"): "MiniLM Large",
}


def _prepare_predictions(results, questions, k, rankings):
    """Check all six conditions against the same questions, labels and source articles."""
    if k not in (3, 5) or questions.empty or questions.split.nunique() != 1:
        raise ValueError("Provide one non-empty split and the frozen k.")
    gold = questions.set_index("qid", verify_integrity=True)
    data = results.copy()
    data["system"] = [LABELS.get(pair) for pair in zip(data.condition, data.corpus.fillna(""))]
    keys = pd.MultiIndex.from_frame(data[["qid", "system"]])
    expected = pd.MultiIndex.from_product([gold.index, SYSTEMS])
    if not keys.is_unique or len(keys) != len(expected) or not expected.isin(keys).all():
        raise ValueError("Expected one answer per QID in each of the six conditions.")

    ref = gold.loc[data.qid].reset_index(drop=True)
    data = data.reset_index(drop=True)
    if not data.split.equals(ref.split) or not data.source_pmid.astype(str).equals(ref.pmid.astype(str)):
        raise ValueError("Prediction split or source PMID does not match the questions.")
    labels = ref.correct_option_number.map({1: "A", 2: "B", 3: "C", 4: "D"})
    if not data.valid.isin([True]).all() or not data.prediction.isin(list("ABCD")).all():
        raise ValueError("Resolve invalid or missing predictions before scoring.")
    if labels.isna().any() or not data.gold.equals(labels):
        raise ValueError("Gold letters do not match the original option order.")
    data["correct"] = data.prediction.eq(labels)

    # Check what actually entered the prompt, including short BM25 lists.
    rag = data.system.isin(RAG_SYSTEMS)
    if not data.loc[rag, "k"].isin([k]).all() or data.loc[~rag, "k"].notna().any():
        raise ValueError("Unexpected k for a generation condition.")
    ids = data.evidence_pmids.fillna("").astype(str)
    if ids[data.system == "Baseline"].ne("").any():
        raise ValueError("Baseline must have no evidence.")
    oracle = data.system == "Oracle"
    if not ids[oracle].eq(data.loc[oracle, "source_pmid"].astype(str)).all():
        raise ValueError("Each Oracle prompt must contain exactly its source article.")

    ranked = rankings.set_index(["qid", "retriever", "corpus"], verify_integrity=True)
    order = pd.MultiIndex.from_frame(data.loc[rag, ["qid", "condition", "corpus"]])
    columns = [f"top_{i}_pmid" for i in range(1, k + 1)]
    top = ranked.loc[order, columns]
    ordered = ["|".join(str(p) for p in row if pd.notna(p)) for row in top.itertuples(index=False)]
    if ids[rag].tolist() != ordered:
        raise ValueError("RAG evidence differs from the top-k ranking or is out of order.")
    data["source_in_top_k"] = pd.Series(pd.NA, index=data.index, dtype="boolean")
    data.loc[rag, "source_in_top_k"] = [
        str(pmid) in evidence.split("|") for pmid, evidence in zip(data.loc[rag, "source_pmid"], ordered)
    ]
    hits = data.loc[rag, "source_in_top_k"].to_numpy(dtype=bool)
    if not np.array_equal(hits, ranked.loc[order, f"recall_at_{k}"].to_numpy()):
        raise ValueError("Source membership differs between retrieval and generation.")
    return data


def _accuracy_intervals(scores):
    """Use the same QID bootstrap as retrieval for the six planned comparisons."""
    s = scores.astype(float)
    return _paired_intervals({
        "Oracle - Baseline": s["Oracle"] - s["Baseline"],
        "BM25 Large - Baseline": s["BM25 Large"] - s["Baseline"],
        "MiniLM Large - Baseline": s["MiniLM Large"] - s["Baseline"],
        "MiniLM Large - BM25 Large": s["MiniLM Large"] - s["BM25 Large"],
        "BM25 Large - Small": s["BM25 Large"] - s["BM25 Small"],
        "MiniLM Large - Small": s["MiniLM Large"] - s["MiniLM Small"],
    })


def _conditional_accuracy(data, scores):
    """Each RAG system defines its own matched baseline subsets."""
    rows = []
    for system in RAG_SYSTEMS:
        hits = data.loc[data.system == system].set_index("qid").source_in_top_k
        for found in (True, False):
            qids = hits.index[hits.eq(found)]
            matched = scores.loc[qids, ["Baseline", system]]
            baseline, rag = matched.mean() if len(qids) else (np.nan, np.nan)
            rows.append(dict(system=system, source="Retrieved" if found else "Missed",
                             n=len(qids), baseline_accuracy=baseline, rag_accuracy=rag,
                             delta_pp=100 * (rag - baseline)))
    return pd.DataFrame(rows)


def evaluate_generation(results, questions, rankings, k):
    """Return accuracy, paired differences, matched subsets and compact predictions."""
    data = _prepare_predictions(results, questions, k, rankings)
    scores = data.pivot(index="qid", columns="system", values="correct")[list(SYSTEMS)]
    overall = pd.DataFrame({"n": scores.count(), "n_correct": scores.sum(),
                            "accuracy": scores.mean()}).reset_index()
    return {
        "overall": overall,
        "accuracy_differences": _accuracy_intervals(scores),
        "by_source": _conditional_accuracy(data, scores),
        "predictions": data[["qid", "split", "system", "k", "gold", "prediction",
                             "correct", "source_in_top_k"]],
    }
