# statute: finding the law articles that answer a citizen's question

[![CI](https://github.com/Adversitas/legal-statute-retrieval/actions/workflows/ci.yml/badge.svg)](https://github.com/Adversitas/legal-statute-retrieval/actions/workflows/ci.yml)

A citizen asks *"Quels frais peut-on ajouter lors d'un recouvrement amiable ?"*. The answer sits in two or three articles among 22,633 Belgian statutory articles written in legal French, which rarely use the citizen's words. This repo measures, on the public **BSARD** benchmark, what actually helps a legal-search / RAG retriever close that vocabulary gap:

- **BM25** over normalised French tokens (accents stripped, light stemming, article heading path indexed with the body);
- **multilingual-e5-small**, zero-shot;
- the same encoder **fine-tuned** for 4 epochs on the 886 BSARD training questions (contrastive, in-batch negatives);
- **hybrid** reciprocal-rank fusion of BM25 and the fine-tuned encoder;
- **HyDE**: a local Qwen2.5-1.5B-Instruct writes a hypothetical law article for the question, and its embedding is mixed with the question's;
- **LLM reranking**: Qwen2.5-1.5B scores each of the fine-tuned encoder's top 20 with a yes/no relevance logit.

Everything runs locally on one 8 GB laptop GPU (RTX 4060). Test set: the 222 BSARD test questions, retrieval over the full corpus.

## Results (222 test questions, 22,633 articles)

| Method | R@5 | R@20 | R@100 | MRR@10 | nDCG@10 | R-prec |
|---|---:|---:|---:|---:|---:|---:|
| BM25 (French tokens, light stemming) | 0.223 | 0.341 | 0.581 | 0.277 | 0.229 | 0.160 |
| multilingual-e5-small, zero-shot | 0.174 | 0.368 | 0.565 | 0.224 | 0.199 | 0.107 |
| **multilingual-e5-small, fine-tuned on BSARD train** | **0.402** | **0.592** | 0.783 | **0.481** | **0.426** | **0.305** |
| RRF(BM25, e5 fine-tuned) | 0.328 | 0.557 | **0.785** | 0.388 | 0.355 | 0.255 |
| e5 fine-tuned, query + Qwen2.5-1.5B HyDE article | 0.339 | 0.528 | 0.762 | 0.374 | 0.343 | 0.223 |
| RRF(BM25, HyDE) | 0.325 | 0.533 | 0.763 | 0.368 | 0.341 | 0.223 |
| e5 fine-tuned top-20 reranked by Qwen2.5-1.5B (yes/no logit) | 0.333 | 0.592 | 0.783 | 0.382 | 0.356 | 0.211 |

Recall is the share of a question's gold articles found (a question has 4.8 gold articles on average, up to 57). Macro-averaged over questions. Raw numbers: [`results/metrics.json`](results/metrics.json); ranked lists: `results/runs/`.

**Where the vocabulary gap bites.** Questions split into thirds by how many of their content words appear in their gold articles (low: 0-29 %, mid: 30-50 %, high: 50-100 %), R@20:

| Method | low overlap | mid | high |
|---|---:|---:|---:|
| BM25 | 0.097 | 0.378 | 0.547 |
| e5 zero-shot | 0.217 | 0.430 | 0.458 |
| e5 fine-tuned | **0.481** | **0.644** | 0.649 |
| RRF(BM25, e5 fine-tuned) | 0.391 | 0.610 | **0.671** |
| HyDE | 0.418 | 0.585 | 0.582 |

### What this says

1. **A few hundred labelled questions beat every prompt trick.** Fine-tuning a 118M-parameter encoder for about 25 minutes more than doubles R@5 (0.174 to 0.402) and MRR@10 (0.224 to 0.481). It is the only method that works on the low-overlap third, where BM25 finds under 10 % of the gold articles.
2. **Hybrid search is not free.** Fusing BM25 with the fine-tuned encoder adds nothing at R@100 (0.783 to 0.785) and costs 7 points of R@5: BM25 pulls lexically similar but wrong articles into the top ranks. It only helps on questions that already share words with the law (high-overlap R@20 0.649 to 0.671).
3. **HyDE with a small LLM hurts.** Qwen2.5-1.5B writes fluent but invented law ("La Wallonie est un territoire souverain…"); its embedding drags the query toward the wrong articles. R@5 drops from 0.402 to 0.339.
4. **A 1.5B yes/no reranker is worse than the encoder it reranks.** Same top 20 (R@20 unchanged), but MRR@10 falls from 0.481 to 0.382: the generic model does not know Belgian law better than the domain-tuned encoder. A reranker needs domain data (or a much larger model) to earn its latency (239 s for 222 questions here).

## Architecture

```mermaid
flowchart LR
    Q[Citizen question] --> BM[BM25<br/>French tokens]
    Q --> E5[e5-small<br/>zero-shot / fine-tuned]
    Q --> G[Qwen2.5-1.5B<br/>HyDE article] --> E5
    C[(22,633 articles<br/>heading path + body)] --> BM
    C --> IDX[(e5 vectors)]
    E5 --> IDX
    BM --> F[RRF fusion]
    IDX --> F
    IDX --> RR[Qwen2.5-1.5B<br/>yes/no rerank top-20]
    F --> M[Metrics<br/>R@k, MRR, nDCG, R-prec<br/>by lexical-overlap tercile]
    RR --> M
    IDX --> M
    T[886 train questions] -->|contrastive fine-tuning| E5
```

- `statute.text` French normalisation; `statute.lexical` BM25; `statute.dense` e5 encoding, search and fine-tuning loop (one gold article per question per epoch, so a batch never holds two positives of the same question); `statute.llm` Qwen HyDE generation and last-token yes/no scoring (`logits_to_keep=1`); `statute.fusion` RRF; `statute.metrics`; `statute.analysis` overlap buckets; `statute.cli` the pipeline.

## How to run

```bash
pip install -e ".[models,dev]"
statute download              # BSARD files from the Hugging Face Hub into data/raw (not in git)
statute run all               # bm25, e5, finetune, e5_ft, hybrid, hyde (+ hybrid_hyde), rerank
statute report                # results/metrics.json + markdown table
pytest -q && ruff check . && ruff format --check .
```

Single stages: `statute run bm25`, `statute run finetune`, `statute run rerank --rerank-base e5_ft`, etc. Models used: `intfloat/multilingual-e5-small`, `Qwen/Qwen2.5-1.5B-Instruct` (fp16). Timings on an RTX 4060 laptop: BM25 37 s, e5 indexing + search 87-151 s, fine-tuning about 25 min, HyDE 281 s, reranking 239 s.

## Limitations

- One seed, one split: 222 test questions, so differences of 2-3 points are within noise; the large gaps above (fine-tuning, HyDE, reranking) are not.
- The fine-tuning recipe is basic (4 epochs, batch 32, 256 tokens, no hard negatives, no validation split); BSARD's hard BM25 negatives and longer inputs would likely help further.
- Articles longer than 2,000 characters are truncated before encoding, and the reranker sees 900 characters; some gold articles are much longer.
- Only small local models: a larger reranker or HyDE generator could change conclusions 3 and 4. They show what a 1.5B model does, not what LLM reranking can do in general.
- BSARD covers Belgian law (French-language); French law (Légifrance) would need its own labelled questions.

## En bref (FR)

Recherche des articles de loi qui répondent à la question d'un citoyen (jeu de données public BSARD : 22 633 articles de droit belge en français, 222 questions de test). Comparaison mesurée de BM25, d'un encodeur multilingual-e5-small (zéro-shot puis fine-tuné sur les 886 questions d'entraînement), de la fusion hybride RRF, de HyDE et d'un reranking par Qwen2.5-1.5B en local. Résultat principal : le fine-tuning de l'encodeur fait passer le R@5 de 0,17 à 0,40 et le MRR@10 de 0,22 à 0,48, et c'est la seule méthode efficace quand la question n'emploie pas le vocabulaire juridique ; l'hybride BM25 dégrade le haut du classement, et HyDE comme le reranking par un petit LLM généraliste font baisser les scores.

## License and data

Code: MIT. Data: BSARD (Louis & Spanakis, ACL 2022), CC BY-NC-SA 4.0, downloaded at run time from `maastrichtlawtech/bsard` and not redistributed here.
