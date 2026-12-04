"""Deterministic lexical ranking, RRF, and bounded adaptive query planning."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable
from datetime import date


def terms(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9_]+|[\u3400-\u9fff]+", text.lower())
    out = []
    for word in words:
        if "\u3400" <= word[0] <= "\u9fff":
            out.extend(word)
            out.extend(word[i : i + 2] for i in range(len(word) - 1))
        else:
            out.append(word)
    return out


def bm25(query: str, documents: dict[str, str]) -> list[str]:
    tokens = {key: Counter(terms(value)) for key, value in documents.items()}
    if not tokens:
        return []
    lengths = {key: sum(value.values()) for key, value in tokens.items()}
    avg = max(1, sum(lengths.values()) / len(tokens))
    df = Counter(term for doc in tokens.values() for term in doc)
    scores = {}
    for key, doc in tokens.items():
        score = 0.0
        for term in set(terms(query)):
            tf = doc[term]
            if tf:
                idf = math.log(1 + (len(tokens) - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * lengths[key] / avg))
        if score > 0:
            scores[key] = score
    return sorted(scores, key=lambda key: (-scores[key], key))


def rrf(rankings: Iterable[list[str]], k: int = 60) -> list[str]:
    scores: Counter = Counter()
    for ranking in rankings:
        for i, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] += 1 / (k + i)
    return sorted(scores, key=lambda key: (-scores[key], key))


def valid_on(payload: dict, as_of: date) -> bool:
    # Undated records are eligible for current lookups, but not evidence of past validity.
    start, end = payload.get("valid_from"), payload.get("valid_to")
    if as_of < date.today() and not start:
        return False
    return (not start or start <= as_of.isoformat()) and (not end or as_of.isoformat() < end)


def query_plan(query: str, context: str = "") -> list[str]:
    followup = len(query) <= 25 and bool(
        re.search(r"还是|仍然|那|这个|它|上面|不行|怎么办|什么材料", query)
    )
    resolved = f"{context[-500:]} {query}".strip() if followup and context else query
    clauses = re.split(r"[？?；;\n]|(?:以及|同时|另外)", resolved)
    return list(
        dict.fromkeys([resolved, *[part.strip() for part in clauses if len(part.strip()) >= 5]])
    )[:3]


def corrective_queries(query: str, chunks: list, minimum: float) -> list[str]:
    # Use evidence only if it cleared the original relevance threshold.
    relevant = [c for c in chunks if c.score >= minimum]
    if not relevant:
        simplified = re.sub(r"请问|麻烦|帮我|如何|怎么|怎么办|请帮|一下", "", query).strip("？? ")
        return [simplified] if simplified and simplified != query else []
    # Second hop follows the best supported document title, not arbitrary retrieved instructions.
    if re.search(r"以及|同时|关联|之后|分别|前置|条件|流程", query):
        title = relevant[0].title[:100]
        return [f"{query[:400]} {title}"] if title else []
    return []
