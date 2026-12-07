| Method | R@5 | R@20 | R@100 | MRR@10 | nDCG@10 | R-prec |
|---|---:|---:|---:|---:|---:|---:|
| BM25 (French tokens, light stemming) | 0.223 | 0.341 | 0.581 | 0.277 | 0.229 | 0.160 |
| multilingual-e5-small, zero-shot | 0.174 | 0.368 | 0.565 | 0.224 | 0.199 | 0.107 |
| multilingual-e5-small, fine-tuned on BSARD train | 0.402 | 0.592 | 0.783 | 0.481 | 0.426 | 0.305 |
| RRF(BM25, e5 fine-tuned) | 0.328 | 0.557 | 0.785 | 0.388 | 0.355 | 0.255 |
| e5 fine-tuned, query + Qwen2.5-1.5B HyDE article | 0.339 | 0.528 | 0.762 | 0.374 | 0.343 | 0.223 |
| RRF(BM25, HyDE) | 0.325 | 0.533 | 0.763 | 0.368 | 0.341 | 0.223 |
| e5 fine-tuned top-20 reranked by Qwen2.5-1.5B (yes/no logit) | 0.333 | 0.592 | 0.783 | 0.382 | 0.356 | 0.211 |
