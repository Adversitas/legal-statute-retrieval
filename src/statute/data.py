"""Loading BSARD: 22,633 Belgian statutory articles (French) and citizens' questions."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

REPO_ID = "maastrichtlawtech/bsard"
FILES = ("articles.csv", "questions_train.csv", "questions_test.csv", "LICENSE.txt")


@dataclass
class Question:
    qid: int
    text: str
    category: str
    subcategory: str
    gold: set[int] = field(default_factory=set)


def parse_ids(cell: object) -> set[int]:
    """'12,15, 40' -> {12, 15, 40}; empty or NaN -> set()."""
    if cell is None or (isinstance(cell, float) and cell != cell):
        return set()
    return {int(x) for x in str(cell).split(",") if x.strip()}


def article_text(row: pd.Series, max_chars: int | None = None) -> str:
    """The text that gets indexed: the article's place in the law, then its body.

    The heading path (code, book, chapter, section) carries words a citizen uses
    ("bail", "divorce") that the article body often does not repeat.
    """
    head = str(row.get("description") or "").strip()
    code = str(row.get("code") or "").strip()
    body = str(row.get("article") or "").strip()
    text = " | ".join(p for p in (code, head, body) if p and p != "nan")
    return text[:max_chars] if max_chars else text


def load_articles(raw: Path) -> pd.DataFrame:
    df = pd.read_csv(raw / "articles.csv")
    df["text"] = df.apply(article_text, axis=1)
    return df[["id", "reference", "code", "text"]].reset_index(drop=True)


def load_questions(raw: Path, split: str) -> list[Question]:
    df = pd.read_csv(raw / f"questions_{split}.csv")
    return [
        Question(
            qid=int(r.id),
            text=str(r.question).strip(),
            category=str(r.category),
            subcategory=str(r.subcategory),
            gold=parse_ids(r.article_ids),
        )
        for r in df.itertuples()
    ]


def download(raw: Path) -> None:
    from huggingface_hub import hf_hub_download

    raw.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        hf_hub_download(REPO_ID, name, repo_type="dataset", local_dir=str(raw))
