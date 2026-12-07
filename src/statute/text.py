"""French text normalisation for lexical retrieval."""

from __future__ import annotations

import re
import unicodedata

# Short French function-word list; legal content words are kept on purpose.
STOPWORDS = frozenset(
    """a au aux avec ce ces cet cette d dans de des du elle en est et etre il ils
    je l la le les leur lui ma mais me meme mes mon ne nos notre nous on ou par pas
    pour qu que qui sa se ses son sont sur ta te tes ton tu un une vos votre vous y
    peut quels quelles quel quelle comment""".split()
)

_TOKEN = re.compile(r"[a-z0-9]+")


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def light_stem(token: str) -> str:
    """Very light French suffix stripping (plurals, a few derivations).

    Enough to match "loyers"/"loyer" and "expulsions"/"expulsion" without a
    full Snowball dependency; numbers are left alone.
    """
    if token.isdigit() or len(token) <= 4:
        return token
    for suffix in ("ements", "ement", "ations", "ation", "euses", "euse", "aux", "es", "s", "x"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)] + ("al" if suffix == "aux" else "")
    return token


def tokenize(text: str) -> list[str]:
    words = _TOKEN.findall(strip_accents(text.lower()))
    return [light_stem(w) for w in words if w not in STOPWORDS and len(w) > 1]
