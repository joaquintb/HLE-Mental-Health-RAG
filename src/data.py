"""Load MHQA questions and select nested PubMed corpora for retrieval and generation."""

import pandas as pd

from .config import PROCESSED_DIR

KB_DIR = PROCESSED_DIR / "kb"
CORPORA = ("small", "medium", "large")


def load_questions(split: str = "dev") -> pd.DataFrame:
    """Return clean questions with an available source abstract for one split."""
    if split not in ("dev", "test"):
        raise ValueError("Choose 'dev' or 'test'.")

    # A QID identifies a question. Several questions can share the same PMID.
    types = {"qid": int, "pmid": str, "clean": bool}
    questions = pd.read_csv(PROCESSED_DIR / "questions.csv", dtype=types)
    eligibility = pd.read_csv(KB_DIR / "eligibility.csv", dtype={**types, "eligible": bool})

    # Check that notebooks 01 and 02 agree before filtering out any questions.
    data = questions.merge(
        eligibility,
        on=["qid", "pmid", "split", "clean"],
        how="left",
        validate="one_to_one",
    )
    if not data.qid.is_unique or data.eligible.isna().any() or len(data) != len(eligibility):
        raise ValueError("Question IDs or metadata differ between notebooks 01 and 02.")

    # Apply the same evaluation rule in retrieval and generation.
    keep = (data.split == split) & data.clean & data.eligible
    return data.loc[keep].reset_index(drop=True)


def load_knowledge_base() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load all articles and passages once, in the order saved by notebook 02."""
    articles = pd.read_csv(
        KB_DIR / "articles.csv", dtype={"pmid": str, **dict.fromkeys(CORPORA, bool)}
    )
    passages = pd.read_csv(KB_DIR / "passages.csv", dtype={"pmid": str})

    if not articles.pmid.is_unique or not passages.chunk_id.is_unique:
        raise ValueError("Expected one row per PMID in articles and per chunk ID in passages.")
    if set(articles.pmid) != set(passages.pmid):
        raise ValueError("Articles and passages must cover the same PMIDs.")

    small, medium, large = (set(articles.loc[articles[size], "pmid"]) for size in CORPORA)
    if not small < medium < large or large != set(articles.pmid):
        raise ValueError("Expected nested corpora with every article in Large.")

    return articles, passages


def select_corpus(
    articles: pd.DataFrame, passages: pd.DataFrame, size: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select the articles and passages belonging to Small, Medium or Large."""
    if size not in CORPORA:
        raise ValueError(f"Unknown corpus {size!r}. Choose from {CORPORA}.")

    # Corpus membership depends only on the article, regardless of the question split.
    selected_articles = articles.loc[articles[size]]
    selected_passages = passages.loc[passages.pmid.isin(selected_articles.pmid)]

    # Keep the original row indices to select matching rows in the embedding matrix.
    return selected_articles, selected_passages
