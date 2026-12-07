"""Command line: download data, run each retrieval method, write metrics and report."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import data
from .analysis import lexical_overlap, recall_by_bucket, terciles
from .fusion import rrf
from .metrics import evaluate

RAW = Path("data/raw")
CACHE = Path("data/cache")
RESULTS = Path("results")
RUNS = RESULTS / "runs"
FT_DIR = Path("models/e5-small-bsard")

METHODS = [
    ("bm25", "BM25 (French tokens, light stemming)"),
    ("e5", "multilingual-e5-small, zero-shot"),
    ("e5_ft", "multilingual-e5-small, fine-tuned on BSARD train"),
    ("hybrid", "RRF(BM25, e5 fine-tuned)"),
    ("hyde", "e5 fine-tuned, query + Qwen2.5-1.5B HyDE article"),
    ("hybrid_hyde", "RRF(BM25, HyDE)"),
    ("rerank", "e5 fine-tuned top-20 reranked by Qwen2.5-1.5B (yes/no logit)"),
]


def _save_run(name: str, run: dict[int, list[int]], seconds: float) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    payload = {"seconds": round(seconds, 1), "run": {str(k): v for k, v in run.items()}}
    (RUNS / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")


def _load_run(name: str) -> dict[int, list[int]]:
    payload = json.loads((RUNS / f"{name}.json").read_text(encoding="utf-8"))
    return {int(k): v for k, v in payload["run"].items()}


def _doc_vectors(model, articles, tag: str) -> np.ndarray:
    from .dense import encode

    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"docs_{tag}.npy"
    if path.exists():
        return np.load(path)
    vecs = encode(model, articles.text.tolist(), "passage")
    np.save(path, vecs)
    return vecs


def stage_bm25(articles, questions) -> None:
    from .lexical import BM25Index

    t0 = time.time()
    index = BM25Index(articles.id.tolist(), articles.text.tolist())
    run = {q.qid: index.search(q.text, 100) for q in questions}
    _save_run("bm25", run, time.time() - t0)


def stage_dense(articles, questions, tag: str, model_path: str) -> None:
    from .dense import encode, load_encoder, search

    t0 = time.time()
    model = load_encoder(model_path)
    dvecs = _doc_vectors(model, articles, tag)
    qvecs = encode(model, [q.text for q in questions], "query")
    ranked = search(qvecs, dvecs, articles.id.tolist(), 100)
    _save_run(tag, {q.qid: r for q, r in zip(questions, ranked, strict=True)}, time.time() - t0)


def stage_finetune(articles) -> None:
    from .dense import finetune

    by_id = dict(zip(articles.id, articles.text, strict=True))
    train = data.load_questions(RAW, "train")
    pairs = [(q.text, [by_id[a] for a in sorted(q.gold) if a in by_id]) for q in train]
    finetune(pairs, FT_DIR)


def stage_hybrid(questions, a: str, b: str, out: str) -> None:
    ra, rb = _load_run(a), _load_run(b)
    _save_run(out, {q.qid: rrf([ra[q.qid], rb[q.qid]])[:100] for q in questions}, 0.0)


def stage_hyde(articles, questions) -> None:
    from .dense import encode, load_encoder, search
    from .llm import Qwen, hyde_prompt

    t0 = time.time()
    gen_path = CACHE / "hyde_test.json"
    if gen_path.exists():
        gens = json.loads(gen_path.read_text(encoding="utf-8"))
    else:
        llm = Qwen()
        texts = llm.generate([hyde_prompt(q.text) for q in questions])
        gens = {str(q.qid): t for q, t in zip(questions, texts, strict=True)}
        gen_path.write_text(json.dumps(gens, ensure_ascii=False, indent=1), encoding="utf-8")
        del llm
    model = load_encoder(str(FT_DIR))
    dvecs = _doc_vectors(model, articles, "e5_ft")
    qv = encode(model, [q.text for q in questions], "query")
    hv = encode(model, [gens[str(q.qid)] for q in questions], "passage")
    mix = qv + hv
    mix /= np.linalg.norm(mix, axis=1, keepdims=True)
    ranked = search(mix, dvecs, articles.id.tolist(), 100)
    _save_run("hyde", {q.qid: r for q, r in zip(questions, ranked, strict=True)}, time.time() - t0)


def stage_rerank(articles, questions, base: str, depth: int = 20) -> None:
    from .llm import Qwen, rerank_prompt

    t0 = time.time()
    first = _load_run(base)
    by_id = dict(zip(articles.id, articles.text, strict=True))
    llm = Qwen()
    run = {}
    for q in questions:
        cands = first[q.qid][:depth]
        scores = llm.yes_no_scores([rerank_prompt(q.text, by_id[c]) for c in cands])
        top = [c for _, c in sorted(zip(scores, cands, strict=True), key=lambda x: -x[0])]
        run[q.qid] = top + first[q.qid][depth:]
    _save_run("rerank", run, time.time() - t0)


def report(articles, questions) -> dict:
    golds = {q.qid: q.gold for q in questions}
    by_id = dict(zip(articles.id, articles.text, strict=True))
    overlap = {
        q.qid: lexical_overlap(q.text, [by_id[a] for a in q.gold if a in by_id]) for q in questions
    }
    buckets = terciles(overlap)
    table, by_bucket, timing = {}, {}, {}
    for name, _ in METHODS:
        path = RUNS / f"{name}.json"
        if not path.exists():
            continue
        run = _load_run(name)
        table[name] = evaluate(run, golds)
        by_bucket[name] = recall_by_bucket(run, golds, buckets, k=20)
        timing[name] = json.loads(path.read_text(encoding="utf-8"))["seconds"]
    out = {
        "n_questions": len(questions),
        "n_articles": len(articles),
        "metrics": table,
        "recall20_by_overlap_tercile": by_bucket,
        "overlap_tercile_bounds": {
            b: [
                round(min(v for q, v in overlap.items() if buckets[q] == b), 3),
                round(max(v for q, v in overlap.items() if buckets[q] == b), 3),
            ]
            for b in ("low", "mid", "high")
        },
        "seconds": timing,
    }
    (RESULTS / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def to_markdown(out: dict) -> str:
    cols = ["R@5", "R@20", "R@100", "MRR@10", "nDCG@10", "R-prec"]
    desc = dict(METHODS)
    lines = ["| Method | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for name, m in out["metrics"].items():
        lines.append(f"| {desc[name]} | " + " | ".join(f"{m[c]:.3f}" for c in cols) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="statute", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="fetch BSARD from the Hugging Face Hub into data/raw")
    r = sub.add_parser("run", help="run one stage (or all) on the test questions")
    r.add_argument(
        "stage",
        choices=["bm25", "e5", "finetune", "e5_ft", "hybrid", "hyde", "rerank", "all"],
    )
    r.add_argument("--rerank-base", default="e5_ft")
    sub.add_parser("report", help="compute metrics.json and print the table")
    args = p.parse_args(argv)

    if args.cmd == "download":
        data.download(RAW)
        return
    articles = data.load_articles(RAW)
    questions = data.load_questions(RAW, "test")
    if args.cmd == "report":
        print(to_markdown(report(articles, questions)))
        return
    stages = (
        ["bm25", "e5", "finetune", "e5_ft", "hybrid", "hyde", "rerank"]
        if args.stage == "all"
        else [args.stage]
    )
    for s in stages:
        print(f"== {s}", flush=True)
        if s == "bm25":
            stage_bm25(articles, questions)
        elif s == "e5":
            from .dense import E5

            stage_dense(articles, questions, "e5", E5)
        elif s == "finetune":
            stage_finetune(articles)
        elif s == "e5_ft":
            stage_dense(articles, questions, "e5_ft", str(FT_DIR))
        elif s == "hybrid":
            stage_hybrid(questions, "bm25", "e5_ft", "hybrid")
        elif s == "hyde":
            stage_hyde(articles, questions)
            stage_hybrid(questions, "bm25", "hyde", "hybrid_hyde")
        elif s == "rerank":
            stage_rerank(articles, questions, args.rerank_base)


if __name__ == "__main__":
    main()
