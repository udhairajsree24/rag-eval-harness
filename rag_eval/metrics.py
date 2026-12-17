"""Lexical proxy metrics for RAG evaluation.

These are deliberately transparent, offline heuristics in the spirit of
RAGAS-style metrics (faithfulness, answer relevance, context precision /
recall) plus citation accuracy. They are proxies, not ground truth: every
score can be traced back to token overlap, which makes regressions easy to
debug in CI. An optional LLM judge (see judge.py) can complement them.
"""
from __future__ import annotations

import math
import re
from collections import Counter

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with",
    "is", "are", "was", "were", "be", "been", "it", "its", "this", "that",
    "as", "at", "by", "from", "what", "which", "who", "when", "where",
    "how", "did", "does", "do", "has", "have", "had", "not", "but",
}

_TOKEN = re.compile(r"[a-z0-9][a-z0-9\-']*")
_CITATION = re.compile(r"\[([A-Za-z0-9_\-]+)\]")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def split_claims(answer: str) -> list[str]:
    """Split an answer into sentence-level claims (citations stripped)."""
    cleaned = _CITATION.sub("", answer)
    parts = re.split(r"(?<=[.!?])\s+", cleaned.strip())
    return [p.strip() for p in parts if len(tokenize(p)) >= 3]


def extract_citations(answer: str) -> list[str]:
    return _CITATION.findall(answer)


def _overlap_ratio(needle: list[str], haystack: set[str]) -> float:
    if not needle:
        return 0.0
    return sum(1 for t in set(needle) if t in haystack) / len(set(needle))


def _cosine(a: list[str], b: list[str]) -> float:
    if not a or not b:
        return 0.0
    ca, cb = Counter(a), Counter(b)
    dot = sum(ca[t] * cb[t] for t in ca.keys() & cb.keys())
    norm = math.sqrt(sum(v * v for v in ca.values())) * math.sqrt(
        sum(v * v for v in cb.values())
    )
    return dot / norm if norm else 0.0


def faithfulness(answer: str, contexts: list[str], threshold: float = 0.5) -> float:
    """Fraction of answer claims supported by the retrieved contexts.

    A claim counts as supported when at least `threshold` of its content
    tokens appear somewhere in the contexts.
    """
    claims = split_claims(answer)
    if not claims:
        return 0.0
    context_tokens = set()
    for c in contexts:
        context_tokens.update(tokenize(c))
    supported = sum(
        1 for claim in claims
        if _overlap_ratio(tokenize(claim), context_tokens) >= threshold
    )
    return supported / len(claims)


def answer_relevance(question: str, answer: str) -> float:
    """Cosine similarity between question and answer content tokens."""
    return _cosine(tokenize(question), tokenize(_CITATION.sub("", answer)))


def context_precision(
    contexts: list[str], reference: str, threshold: float = 0.15
) -> float:
    """Fraction of retrieved contexts relevant to the reference answer."""
    if not contexts:
        return 0.0
    ref_tokens = set(tokenize(reference))
    relevant = sum(
        1 for c in contexts
        if _overlap_ratio(tokenize(c), ref_tokens) >= threshold
        or _overlap_ratio(list(ref_tokens), set(tokenize(c))) >= threshold
    )
    return relevant / len(contexts)


def context_recall(contexts: list[str], reference: str) -> float:
    """Fraction of reference-answer content tokens covered by contexts."""
    context_tokens = set()
    for c in contexts:
        context_tokens.update(tokenize(c))
    return _overlap_ratio(tokenize(reference), context_tokens)


def citation_accuracy(
    answer: str, contexts_by_id: dict[str, str], threshold: float = 0.4
) -> float:
    """Fraction of citations that exist AND support their sentence.

    Catches the two failure modes that matter in production: fabricated
    citation ids, and real ids attached to claims they don't support.
    Returns 1.0 when the answer makes no citations (nothing to be wrong).
    """
    sentences = re.split(r"(?<=[.!?])\s+", answer.strip())
    checked = correct = 0
    for sentence in sentences:
        for cite_id in extract_citations(sentence):
            checked += 1
            context = contexts_by_id.get(cite_id)
            if context is None:
                continue  # fabricated id
            claim_tokens = tokenize(_CITATION.sub("", sentence))
            if _overlap_ratio(claim_tokens, set(tokenize(context))) >= threshold:
                correct += 1
    return correct / checked if checked else 1.0
