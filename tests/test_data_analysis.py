import pandas as pd

from statute.analysis import lexical_overlap, recall_by_bucket, terciles
from statute.data import article_text, load_questions, parse_ids
from statute.lexical import BM25Index


def test_parse_ids_handles_lists_blanks_and_nan():
    assert parse_ids("12, 15,40") == {12, 15, 40}
    assert parse_ids(float("nan")) == set()
    assert parse_ids("") == set()


def test_article_text_puts_heading_path_before_body():
    row = pd.Series({"code": "Code civil", "description": "Bail, Loyer", "article": "Le loyer..."})
    assert article_text(row) == "Code civil | Bail, Loyer | Le loyer..."
    assert article_text(row, max_chars=10) == "Code civil"


def test_load_questions_reads_gold_ids(tmp_path):
    pd.DataFrame(
        {
            "id": [1],
            "category": ["Logement"],
            "subcategory": ["Bail"],
            "question": [" Quel préavis ? "],
            "extra_description": [""],
            "article_ids": ["3,4"],
        }
    ).to_csv(tmp_path / "questions_test.csv", index=False)
    (q,) = load_questions(tmp_path, "test")
    assert q.text == "Quel préavis ?" and q.gold == {3, 4}


def test_bm25_ranks_the_matching_article_first():
    index = BM25Index([7, 8, 9], ["bail loyer preavis", "divorce garde enfant", "impot revenu"])
    assert index.search("garde des enfants après le divorce", k=2)[0] == 8


def test_lexical_overlap_and_buckets():
    assert lexical_overlap("préavis du bail", ["Le bail prend fin"]) == 0.5
    buckets = terciles({1: 0.1, 2: 0.5, 3: 0.9})
    assert buckets == {1: "low", 2: "mid", 3: "high"}
    rec = recall_by_bucket({1: [5], 2: [6], 3: [0]}, {1: {5}, 2: {6}, 3: {7}}, buckets, k=1)
    assert rec == {"high": 0.0, "low": 1.0, "mid": 1.0}
