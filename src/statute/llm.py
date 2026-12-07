"""Local Qwen2.5 helpers: HyDE generation and yes/no relevance reranking."""

from __future__ import annotations

from collections.abc import Sequence

QWEN = "Qwen/Qwen2.5-1.5B-Instruct"

HYDE_PROMPT = (
    "Tu es juriste en droit belge. Rédige, en français et en 3 phrases maximum, "
    "le texte d'un article de loi qui répondrait à la question suivante. "
    "N'écris que l'article.\n\nQuestion : {q}"
)

RERANK_PROMPT = (
    "Question d'un citoyen : {q}\n\nArticle de loi :\n{doc}\n\n"
    "Cet article de loi est-il utile pour répondre à la question ? Réponds par Oui ou Non."
)


class Qwen:
    def __init__(self, name: str = QWEN, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to(device)
        self.model.eval()
        self.device = device
        self.yes = self.tok.encode("Oui", add_special_tokens=False)[0]
        self.no = self.tok.encode("Non", add_special_tokens=False)[0]

    def _chat(self, text: str) -> str:
        return self.tok.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
        )

    def generate(self, prompts: Sequence[str], max_new_tokens: int = 120, batch_size: int = 16):
        out = []
        for i in range(0, len(prompts), batch_size):
            chats = [self._chat(p) for p in prompts[i : i + batch_size]]
            enc = self.tok(chats, return_tensors="pt", padding=True).to(self.device)
            with self.torch.no_grad():
                gen = self.model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=self.tok.eos_token_id,
                )
            new = gen[:, enc["input_ids"].shape[1] :]
            out.extend(t.strip() for t in self.tok.batch_decode(new, skip_special_tokens=True))
        return out

    def yes_no_scores(self, prompts: Sequence[str], batch_size: int = 8, max_len: int = 640):
        """logit(Oui) - logit(Non) at the answer position, last token only."""
        scores: list[float] = []
        for i in range(0, len(prompts), batch_size):
            chats = [self._chat(p) for p in prompts[i : i + batch_size]]
            enc = self.tok(
                chats, return_tensors="pt", padding=True, truncation=True, max_length=max_len
            ).to(self.device)
            with self.torch.no_grad():
                logits = self.model(**enc, logits_to_keep=1).logits[:, -1, :].float()
            scores.extend((logits[:, self.yes] - logits[:, self.no]).tolist())
        return scores


def rerank_prompt(question: str, doc: str, doc_chars: int = 900) -> str:
    return RERANK_PROMPT.format(q=question, doc=doc[:doc_chars])


def hyde_prompt(question: str) -> str:
    return HYDE_PROMPT.format(q=question)
