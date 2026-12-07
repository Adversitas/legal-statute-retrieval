"""Dense retrieval with multilingual-e5 (zero-shot or fine-tuned on BSARD train)."""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np

E5 = "intfloat/multilingual-e5-small"
PASSAGE_CHARS = 2000  # e5-small sees 512 tokens; longer articles are cut anyway


def load_encoder(name_or_path: str = E5, device: str | None = None):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name_or_path, device=device)


def encode(model, texts: Sequence[str], prefix: str, batch_size: int = 64) -> np.ndarray:
    emb = model.encode(
        [f"{prefix}: {t[:PASSAGE_CHARS]}" for t in texts],
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return emb.astype(np.float32)


def search(
    qvecs: np.ndarray, dvecs: np.ndarray, ids: Sequence[int], k: int = 100
) -> list[list[int]]:
    ids = np.asarray(ids)
    sims = qvecs @ dvecs.T
    top = np.argpartition(-sims, k, axis=1)[:, :k]
    out = []
    for row, cand in zip(sims, top, strict=True):
        cand = cand[np.argsort(-row[cand])]
        out.append([int(ids[i]) for i in cand])
    return out


def _features(model, texts: Sequence[str]) -> dict:
    """Tokenised batch on the model's device (tensor fields only)."""
    prep = getattr(model, "preprocess", None) or model.tokenize
    feats = prep(list(texts))
    return {k: v.to(model.device) for k, v in feats.items() if hasattr(v, "to")}


def finetune(
    pairs_by_question: Sequence[tuple[str, Sequence[str]]],
    out_dir: Path,
    base: str = E5,
    epochs: int = 4,
    batch_size: int = 32,
    lr: float = 2e-5,
    max_len: int = 256,
    seed: int = 13,
) -> Path:
    """Contrastive fine-tuning with in-batch negatives (MultipleNegativesRanking).

    Each epoch draws one gold article per training question, so a batch never
    holds two positives of the same question (which would be false negatives).
    """
    import torch
    import torch.nn.functional as F

    random.seed(seed)
    torch.manual_seed(seed)
    model = load_encoder(base)
    model.max_seq_length = max_len
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    scale = 20.0
    for epoch in range(epochs):
        batch = [(q, random.choice(list(docs))) for q, docs in pairs_by_question if docs]
        random.shuffle(batch)
        total = 0.0
        for i in range(0, len(batch), batch_size):
            chunk = batch[i : i + batch_size]
            q = _features(model, [f"query: {a}" for a, _ in chunk])
            d = _features(model, [f"passage: {b[:PASSAGE_CHARS]}" for _, b in chunk])
            qe = F.normalize(model(q)["sentence_embedding"], dim=-1)
            de = F.normalize(model(d)["sentence_embedding"], dim=-1)
            logits = scale * qe @ de.T
            loss = F.cross_entropy(logits, torch.arange(len(chunk), device=model.device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(chunk)
        print(f"epoch {epoch + 1}/{epochs} loss {total / len(batch):.4f}", flush=True)
    model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(out_dir))
    return out_dir
