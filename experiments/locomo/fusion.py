from __future__ import annotations

import re
from dataclasses import replace
from typing import Dict, Iterable, List, Optional

from evidence_schema import EvidenceItem


DEFAULT_SOURCE_PRIORS: Dict[str, float] = {
    "S1_recent_raw": 0.95,
    "S2_lightmem": 1.00,
    "S2_summary": 0.90,
    "S4_cold_store": 0.85,
}

_TOKEN_PATTERN = re.compile(r"\b\w+\b")
_NEGATION_TOKENS = {"no", "not", "never", "none", "nobody", "nothing", "without"}


def _tokenize(text: str) -> set[str]:
    return {token.lower() for token in _TOKEN_PATTERN.findall(text)}


def _jaccard(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    union = tokens_a | tokens_b
    if not union:
        return 0.0
    return len(tokens_a & tokens_b) / len(union)


def _has_negation(tokens: set[str]) -> bool:
    return bool(tokens & _NEGATION_TOKENS)


def _compute_consistency(item: EvidenceItem, items: Iterable[EvidenceItem]) -> float:
    item_tokens = _tokenize(item.content)
    overlaps: List[float] = []
    for other in items:
        if other.evidence_id == item.evidence_id:
            continue
        overlap = _jaccard(item_tokens, _tokenize(other.content))
        if overlap > 0:
            overlaps.append(overlap)
    if not overlaps:
        return 0.0
    return sum(overlaps) / len(overlaps)


def _compute_conflict_penalty(item: EvidenceItem, items: Iterable[EvidenceItem], penalty: float) -> float:
    item_tokens = _tokenize(item.content)
    item_has_negation = _has_negation(item_tokens)
    conflicts = 0

    for other in items:
        if other.evidence_id == item.evidence_id:
            continue
        other_tokens = _tokenize(other.content)
        overlap = _jaccard(item_tokens, other_tokens)
        if overlap < 0.2:
            continue
        if item_has_negation != _has_negation(other_tokens):
            conflicts += 1

    return conflicts * penalty


def rule_based_fuse_evidence(
    evidence_items: List[EvidenceItem],
    source_prior: Optional[Dict[str, float]] = None,
    consistency_score_weight: float = 0.2,
    conflict_penalty: float = 0.15,
    max_items: Optional[int] = None,
) -> List[EvidenceItem]:
    """Fuse heterogeneous evidence with simple source priors and lexical agreement."""

    if not evidence_items:
        return []

    priors = dict(DEFAULT_SOURCE_PRIORS)
    if source_prior:
        priors.update(source_prior)

    scored_items: List[EvidenceItem] = []
    for item in evidence_items:
        prior = priors.get(item.source, 1.0)
        consistency = _compute_consistency(item, evidence_items)
        penalty_value = _compute_conflict_penalty(item, evidence_items, conflict_penalty)
        fused_score = (item.score * prior) + (consistency * consistency_score_weight) - penalty_value

        scored_items.append(
            replace(
                item,
                source_prior=prior,
                consistency_score=consistency,
                conflict_penalty=penalty_value,
                fused_score=fused_score,
            )
        )

    deduped: Dict[str, EvidenceItem] = {}
    for item in sorted(scored_items, key=lambda current: current.fused_score, reverse=True):
        content_key = " ".join(_TOKEN_PATTERN.findall(item.content.lower()))
        existing = deduped.get(content_key)
        if existing is None or item.fused_score > existing.fused_score:
            deduped[content_key] = item

    fused_items = sorted(deduped.values(), key=lambda current: current.fused_score, reverse=True)
    if max_items is not None and max_items >= 0:
        return fused_items[:max_items]
    return fused_items
