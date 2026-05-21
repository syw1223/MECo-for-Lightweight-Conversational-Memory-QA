from __future__ import annotations

from collections import Counter
from dataclasses import replace
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from compiler import CompiledEvidencePack
from evidence_schema import EvidenceItem


_TOKEN_PATTERN = re.compile(r"\b\w+\b")
_DATE_PATTERN = re.compile(
    r"\b(?:\d{1,2}\s+[A-Z][a-z]+(?:\s+\d{4})?|\d{4}|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|January|February|March|April|May|June|July|August|September|October|November|December)\b"
)
_RELATIVE_PATTERN = re.compile(
    r"\b(before|after|ago|earlier|later|prior|following|since|week before|month before|day before)\b",
    re.IGNORECASE,
)
_VALUE_PATTERN = re.compile(
    r"\b\d+\b|\"[^\"]+\"|'[^']+'|\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b"
)
_BRIDGE_PATTERN = re.compile(
    r"\b(because|based on|through|via|led to|lead to|caused|from .+ to|so that|which helped)\b",
    re.IGNORECASE,
)
_QUESTION_ENTITY_PATTERN = re.compile(r"\b[A-Z][a-z]+(?:'[a-z]+)?\b")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "be",
    "both",
    "common",
    "did",
    "do",
    "does",
    "for",
    "have",
    "how",
    "in",
    "is",
    "kind",
    "likely",
    "of",
    "same",
    "shared",
    "the",
    "their",
    "they",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "would",
}
_QUESTION_WORDS = {
    "What",
    "When",
    "Where",
    "Who",
    "Why",
    "How",
    "Would",
    "Did",
    "Does",
    "Is",
    "Are",
    "Could",
    "Should",
}

_STRONG_ISSUES = {
    "source_monoculture",
    "session_monoculture",
    "low_session_spread",
}
_TARGET_TYPES = {"temporal", "relation-hop", "commonality"}
_PREFERRED_ALT_SOURCES = ("S4_cold_store", "S1_recent_raw", "S2_summary")


def _row_lookup(rows: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    lookup: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        evidence_id = str(row.get("evidence_id", ""))
        if evidence_id:
            lookup[evidence_id] = dict(row)
    return lookup


def _count_dist(values: Iterable[Optional[str]]) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for value in values:
        if value:
            counter[str(value)] += 1
    return dict(counter)


def _item_speakers(item: EvidenceItem, row: Optional[Dict[str, Any]] = None) -> List[str]:
    speakers: List[str] = []
    if item.speaker_name:
        speakers.append(str(item.speaker_name))
    raw_speakers = item.metadata.get("speaker_names")
    if not isinstance(raw_speakers, list) and row is not None:
        raw_speakers = row.get("speaker_names")
    if isinstance(raw_speakers, list):
        for speaker in raw_speakers:
            if isinstance(speaker, str) and speaker and speaker not in speakers:
                speakers.append(speaker)
    return speakers


def _speaker_dist(
    evidence_ids: Sequence[str],
    item_lookup: Dict[str, EvidenceItem],
    row_lookup: Dict[str, Dict[str, Any]],
) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for evidence_id in evidence_ids:
        item = item_lookup[evidence_id]
        row = row_lookup.get(evidence_id)
        for speaker in _item_speakers(item, row):
            counter[speaker] += 1
    return dict(counter)


def _dominant_key(counts: Dict[str, int]) -> Optional[str]:
    if not counts:
        return None
    return max(counts.items(), key=lambda item: item[1])[0]


def _compile_score(row: Optional[Dict[str, Any]]) -> float:
    if not row:
        return 0.0
    return float(row.get("compile_score", row.get("base_score", 0.0)))


def _token_length(row: Optional[Dict[str, Any]]) -> int:
    if not row:
        return 0
    return int(row.get("token_length", 0))


def _row_preview(row: Optional[Dict[str, Any]]) -> str:
    if not row:
        return ""
    return str(row.get("content_preview", "") or "")


def _tokenize(text: str) -> List[str]:
    return [token.lower() for token in _TOKEN_PATTERN.findall(text)]


def _content_tokens(text: str) -> set[str]:
    return {
        token
        for token in _tokenize(text)
        if token not in _STOPWORDS and len(token) > 1
    }


def _jaccard(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    union = tokens_a | tokens_b
    if not union:
        return 0.0
    return len(tokens_a & tokens_b) / len(union)


def _row_speakers(row: Optional[Dict[str, Any]]) -> List[str]:
    speakers: List[str] = []
    if not row:
        return speakers
    speaker = row.get("speaker_name")
    if isinstance(speaker, str) and speaker:
        speakers.append(speaker)
    raw_speakers = row.get("speaker_names")
    if isinstance(raw_speakers, list):
        for value in raw_speakers:
            if isinstance(value, str) and value and value not in speakers:
                speakers.append(value)
    return speakers


def _row_entities(row: Optional[Dict[str, Any]]) -> List[str]:
    entities: List[str] = []
    for speaker in _row_speakers(row):
        if speaker not in entities:
            entities.append(speaker)
    if not row:
        return entities
    raw_entities = row.get("entity_list")
    if isinstance(raw_entities, list):
        for value in raw_entities:
            if isinstance(value, str) and value and value not in entities:
                entities.append(value)
    return entities


def _extract_question_entities(question: str) -> List[str]:
    entities: List[str] = []
    for token in _QUESTION_ENTITY_PATTERN.findall(question):
        if token in _QUESTION_WORDS:
            continue
        if token not in entities:
            entities.append(token)
    return entities


def _question_keywords(question: str) -> set[str]:
    return _content_tokens(question)


def _row_overlap(question_keywords: set[str], row: Optional[Dict[str, Any]]) -> float:
    row_tokens = _content_tokens(_row_preview(row))
    if not question_keywords or not row_tokens:
        return 0.0
    return len(question_keywords & row_tokens) / max(1, len(question_keywords))


def _row_has_time_anchor(row: Optional[Dict[str, Any]]) -> bool:
    preview = _row_preview(row)
    if not row:
        return False
    return bool(row.get("time_stamp")) or bool(_DATE_PATTERN.search(preview))


def _row_has_relative_relation(row: Optional[Dict[str, Any]]) -> bool:
    if not row:
        return False
    return bool(_RELATIVE_PATTERN.search(_row_preview(row))) or bool(row.get("time_stamp"))


def _row_has_value_anchor(row: Optional[Dict[str, Any]]) -> bool:
    preview = _row_preview(row)
    if not row:
        return False
    return bool(row.get("time_stamp")) or bool(_VALUE_PATTERN.search(preview))


def _top_window_redundant(
    selected_ids: Sequence[str],
    row_lookup: Dict[str, Dict[str, Any]],
    *,
    window: int = 8,
) -> bool:
    top_rows = [row_lookup[evidence_id] for evidence_id in selected_ids[:window] if evidence_id in row_lookup]
    if len(top_rows) < 4:
        return False

    source_counts = _count_dist(row.get("source") for row in top_rows)
    session_counts = _count_dist(row.get("session_id") for row in top_rows)
    speaker_counts = _count_dist(row.get("speaker_name") for row in top_rows)

    return (
        max(source_counts.values(), default=0) >= max(4, len(top_rows) - 1)
        or max(session_counts.values(), default=0) >= 3
        or max(speaker_counts.values(), default=0) >= max(4, len(top_rows) - 1)
    )


def _row_filled_slot_families(
    *,
    row: Optional[Dict[str, Any]],
    question_keywords: set[str],
    question_entities: List[str],
    missing_entities: List[str],
    selected_source_dist: Dict[str, int],
    selected_session_dist: Dict[str, int],
    selected_speakers: set[str],
) -> List[str]:
    if not row:
        return []

    families: List[str] = []
    preview = _row_preview(row)
    row_entities = _row_entities(row)
    row_speakers = _row_speakers(row)
    overlap = _row_overlap(question_keywords, row)

    if overlap >= 0.14:
        families.append("direct_support")
    if overlap >= 0.10 and _row_has_value_anchor(row):
        families.append("exact_value")
    if overlap >= 0.08 and _row_has_time_anchor(row):
        families.append("time_anchor")
    if overlap >= 0.08 and _row_has_relative_relation(row):
        families.append("relative_relation")
    if overlap >= 0.08 and (
        _BRIDGE_PATTERN.search(preview)
        or (row.get("source") and row.get("source") not in selected_source_dist)
        or (row.get("session_id") and row.get("session_id") not in selected_session_dist)
        or len(row_entities) >= 2
    ):
        families.append("bridge")
    if overlap >= 0.08:
        if missing_entities:
            if any(entity.lower() in preview.lower() for entity in missing_entities) or any(
                entity in row_entities for entity in missing_entities
            ):
                families.append("counterpart")
        elif any(speaker not in selected_speakers for speaker in row_speakers) or len(row_entities) >= 2:
            families.append("counterpart")
    if overlap >= 0.08 and row_entities:
        families.append("shared_attribute")

    deduped: List[str] = []
    for family in families:
        if family not in deduped:
            deduped.append(family)
    return deduped


def _selected_missing_entities(
    *,
    question_entities: List[str],
    selected_ids: Sequence[str],
    row_lookup: Dict[str, Dict[str, Any]],
) -> List[str]:
    seen_text = " ".join(
        " ".join(_row_entities(row_lookup.get(evidence_id))) for evidence_id in selected_ids
    ).lower()
    missing: List[str] = []
    for entity in question_entities:
        if entity.lower() not in seen_text:
            missing.append(entity)
    return missing


def _redundancy_against_selected(
    *,
    row: Optional[Dict[str, Any]],
    selected_ids: Sequence[str],
    row_lookup: Dict[str, Dict[str, Any]],
) -> float:
    if not row or not selected_ids:
        return 0.0
    row_tokens = _content_tokens(_row_preview(row))
    scores: List[float] = []
    for evidence_id in selected_ids:
        selected_row = row_lookup.get(evidence_id)
        if not selected_row:
            continue
        scores.append(_jaccard(row_tokens, _content_tokens(_row_preview(selected_row))))
    return max(scores) if scores else 0.0


def _score_correction_candidate(
    *,
    evidence_id: str,
    row_lookup: Dict[str, Dict[str, Any]],
    question_keywords: set[str],
    question_entities: List[str],
    missing_entities: List[str],
    missing_slot_families: List[str],
    selected_ids: Sequence[str],
    selected_source_dist: Dict[str, int],
    selected_session_dist: Dict[str, int],
    selected_speakers: set[str],
) -> Tuple[float, List[str]]:
    row = row_lookup.get(evidence_id)
    filled_slots = [
        family
        for family in _row_filled_slot_families(
            row=row,
            question_keywords=question_keywords,
            question_entities=question_entities,
            missing_entities=missing_entities,
            selected_source_dist=selected_source_dist,
            selected_session_dist=selected_session_dist,
            selected_speakers=selected_speakers,
        )
        if family in missing_slot_families
    ]
    redundancy = _redundancy_against_selected(
        row=row,
        selected_ids=selected_ids,
        row_lookup=row_lookup,
    )

    score = _compile_score(row)
    score += 1.20 * len(filled_slots)
    if row and row.get("source") and row.get("source") not in selected_source_dist:
        score += 0.18
    if row and row.get("session_id") and row.get("session_id") not in selected_session_dist:
        score += 0.18
    score -= 0.35 * redundancy
    score -= min(0.20, _token_length(row) / 900.0)
    return score, filled_slots


def _score_replace_cost(
    *,
    evidence_id: str,
    selected_ids: Sequence[str],
    row_lookup: Dict[str, Dict[str, Any]],
    dominant_source: Optional[str],
    dominant_session: Optional[str],
    stable_required_families: List[str],
    question_keywords: set[str],
    question_entities: List[str],
    missing_entities: List[str],
    selected_source_dist: Dict[str, int],
    selected_session_dist: Dict[str, int],
    selected_speakers: set[str],
) -> float:
    row = row_lookup.get(evidence_id)
    if not row:
        return -1.0

    row_slot_families = _row_filled_slot_families(
        row=row,
        question_keywords=question_keywords,
        question_entities=question_entities,
        missing_entities=missing_entities,
        selected_source_dist=selected_source_dist,
        selected_session_dist=selected_session_dist,
        selected_speakers=selected_speakers,
    )
    redundancy = _redundancy_against_selected(
        row=row,
        selected_ids=[value for value in selected_ids if value != evidence_id],
        row_lookup=row_lookup,
    )
    rank_index = next((idx for idx, value in enumerate(selected_ids) if value == evidence_id), len(selected_ids))

    score = 0.0
    if dominant_source and row.get("source") == dominant_source:
        score += 0.45
    if dominant_session and row.get("session_id") == dominant_session:
        score += 0.35
    score += 0.30 * redundancy
    score += 0.25 * (1.0 - max(0.0, min(1.0, _compile_score(row))))
    score += min(0.20, _token_length(row) / 700.0)
    score += min(0.25, max(0, rank_index - 1) * 0.04)
    if not set(row_slot_families) & set(stable_required_families):
        score += 0.20
    if rank_index < 2:
        score -= 0.80
    return score


def _build_protected_ids(
    *,
    selected_ids: Sequence[str],
    row_lookup: Dict[str, Dict[str, Any]],
    stable_required_families: List[str],
    question_keywords: set[str],
    question_entities: List[str],
    missing_entities: List[str],
    selected_source_dist: Dict[str, int],
    selected_session_dist: Dict[str, int],
    selected_speakers: set[str],
) -> set[str]:
    protected_ids = set(selected_ids[:2])
    for family in stable_required_families:
        supporting_rows: List[Tuple[float, str]] = []
        for evidence_id in selected_ids:
            row = row_lookup.get(evidence_id)
            row_families = _row_filled_slot_families(
                row=row,
                question_keywords=question_keywords,
                question_entities=question_entities,
                missing_entities=missing_entities,
                selected_source_dist=selected_source_dist,
                selected_session_dist=selected_session_dist,
                selected_speakers=selected_speakers,
            )
            if family in row_families:
                supporting_rows.append((_compile_score(row), evidence_id))
        if supporting_rows:
            supporting_rows.sort(reverse=True)
            protected_ids.add(supporting_rows[0][1])
    return protected_ids


def _build_selection_state(
    compiled_pack: CompiledEvidencePack,
    candidate_pool: Sequence[EvidenceItem],
) -> Tuple[List[str], Dict[str, EvidenceItem], Dict[str, Dict[str, Any]]]:
    item_lookup = {item.evidence_id: item for item in candidate_pool}
    for item in compiled_pack.evidence_items:
        item_lookup.setdefault(item.evidence_id, item)

    row_lookup = _row_lookup(compiled_pack.candidate_rows)
    if compiled_pack.selected_rows:
        selected_rows = sorted(
            (dict(row) for row in compiled_pack.selected_rows),
            key=lambda row: int(row.get("selected_rank") or 10 ** 9),
        )
        selected_ids = [str(row["evidence_id"]) for row in selected_rows]
    else:
        selected_ids = [item.evidence_id for item in compiled_pack.evidence_items]
    return selected_ids, item_lookup, row_lookup


def _should_trigger_light_correction(
    compiled_pack: CompiledEvidencePack,
    validation_result: Dict[str, Any],
    selected_ids: Sequence[str],
    row_lookup: Dict[str, Dict[str, Any]],
) -> Tuple[bool, List[str]]:
    if not validation_result.get("need_repack_hint", False):
        return False, []

    criteria: List[str] = []
    fillable_slots = list(validation_result.get("fillable_slots_in_candidate_pool", []))
    swappable_tail_count = int(validation_result.get("swappable_tail_count", 0))
    if fillable_slots and swappable_tail_count >= 1:
        criteria.append("fillable_slot_repair")
        criteria.extend(f"slot:{slot_name}" for slot_name in fillable_slots[:3])

    issues = set(validation_result.get("issues", []))
    for issue in sorted(_STRONG_ISSUES):
        if issue in issues:
            criteria.append(issue)
    if compiled_pack.question_type_hint in _TARGET_TYPES:
        criteria.append(f"type:{compiled_pack.question_type_hint}")
    if _top_window_redundant(selected_ids, row_lookup):
        criteria.append("top_window_redundancy")

    if fillable_slots and swappable_tail_count >= 1:
        return True, criteria
    return len(criteria) >= 2, criteria


def _current_token_total(selected_ids: Sequence[str], row_lookup: Dict[str, Dict[str, Any]]) -> int:
    return sum(_token_length(row_lookup.get(evidence_id)) for evidence_id in selected_ids)


def _eligible_victim_ids(
    selected_ids: Sequence[str],
    row_lookup: Dict[str, Dict[str, Any]],
    *,
    protected_ids: set[str],
    dominant_source: Optional[str] = None,
    dominant_session: Optional[str] = None,
) -> List[str]:
    victims: List[str] = []
    for evidence_id in reversed(selected_ids):
        if evidence_id in protected_ids:
            continue
        row = row_lookup.get(evidence_id, {})
        if dominant_source and row.get("source") != dominant_source:
            continue
        if dominant_session and row.get("session_id") != dominant_session:
            continue
        victims.append(evidence_id)
    if victims:
        victims.sort(
            key=lambda evidence_id: (
                _token_length(row_lookup.get(evidence_id)),
                -_compile_score(row_lookup.get(evidence_id)),
            ),
            reverse=True,
        )
        return victims
    fallback = [evidence_id for evidence_id in reversed(selected_ids) if evidence_id not in protected_ids]
    fallback.sort(
        key=lambda evidence_id: (
            _token_length(row_lookup.get(evidence_id)),
            -_compile_score(row_lookup.get(evidence_id)),
        ),
        reverse=True,
    )
    return fallback


def _apply_swap(
    *,
    selected_ids: List[str],
    current_token_total: int,
    row_lookup: Dict[str, Dict[str, Any]],
    candidate_id: str,
    victim_candidates: Sequence[str],
    selected_id_set: set[str],
    protected_ids: set[str],
    token_budget: int,
    score_slack: float = 0.35,
    candidate_priority: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    candidate_row = row_lookup.get(candidate_id)
    if candidate_row is None:
        return None
    candidate_score = float(candidate_priority) if candidate_priority is not None else _compile_score(candidate_row)
    candidate_tokens = _token_length(candidate_row)

    for victim_id in victim_candidates:
        victim_row = row_lookup.get(victim_id)
        if victim_row is None:
            continue
        victim_score = _compile_score(victim_row)
        victim_tokens = _token_length(victim_row)
        new_token_total = current_token_total - victim_tokens + candidate_tokens
        if token_budget > 0 and new_token_total > token_budget:
            continue
        if candidate_score + score_slack < victim_score:
            continue

        victim_index = selected_ids.index(victim_id)
        selected_ids[victim_index] = candidate_id
        selected_id_set.remove(victim_id)
        selected_id_set.add(candidate_id)
        protected_ids.add(candidate_id)
        return {
            "victim_id": victim_id,
            "candidate_id": candidate_id,
            "new_token_total": new_token_total,
        }
    return None


def _source_priority(source: Optional[str]) -> int:
    if source is None:
        return len(_PREFERRED_ALT_SOURCES) + 1
    try:
        return _PREFERRED_ALT_SOURCES.index(source)
    except ValueError:
        return len(_PREFERRED_ALT_SOURCES)


def _find_source_rebalance_candidate(
    *,
    selected_id_set: set[str],
    row_lookup: Dict[str, Dict[str, Any]],
    dominant_source: Optional[str],
) -> Optional[str]:
    if not dominant_source:
        return None

    candidates: List[Tuple[int, float, str]] = []
    for evidence_id, row in row_lookup.items():
        if evidence_id in selected_id_set:
            continue
        source = row.get("source")
        if not source or source == dominant_source:
            continue
        candidates.append(
            (
                -_source_priority(source),
                _compile_score(row),
                evidence_id,
            )
        )
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def _find_session_rebalance_candidate(
    *,
    selected_id_set: set[str],
    selected_sessions: set[str],
    row_lookup: Dict[str, Dict[str, Any]],
) -> Optional[str]:
    candidates: List[Tuple[int, float, str]] = []
    for evidence_id, row in row_lookup.items():
        if evidence_id in selected_id_set:
            continue
        session_id = row.get("session_id")
        if not session_id or session_id in selected_sessions:
            continue
        source_bonus = 1 if row.get("source") == "S4_cold_store" else 0
        candidates.append((source_bonus, _compile_score(row), evidence_id))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def _has_time_anchor(item: EvidenceItem) -> bool:
    return bool(item.time_stamp) or bool(_DATE_PATTERN.search(item.content)) or bool(_RELATIVE_PATTERN.search(item.content))


def _type_bonus(
    question_type_hint: str,
    item: EvidenceItem,
    row: Dict[str, Any],
    *,
    seen_sources: set[str],
    seen_sessions: set[str],
    seen_speakers: set[str],
) -> Tuple[int, int, int]:
    session_id = row.get("session_id")
    source = row.get("source")
    speakers = _item_speakers(item, row)

    if question_type_hint == "temporal":
        return (
            1 if _has_time_anchor(item) else 0,
            1 if session_id and session_id not in seen_sessions else 0,
            1 if source and source not in seen_sources else 0,
        )
    if question_type_hint == "relation-hop":
        return (
            1 if session_id and session_id not in seen_sessions else 0,
            1 if source and source not in seen_sources else 0,
            1 if any(speaker not in seen_speakers for speaker in speakers) else 0,
        )
    if question_type_hint == "commonality":
        return (
            1 if any(speaker not in seen_speakers for speaker in speakers) else 0,
            1 if session_id and session_id not in seen_sessions else 0,
            1 if source and source not in seen_sources else 0,
        )
    return (
        1 if source and source not in seen_sources else 0,
        1 if session_id and session_id not in seen_sessions else 0,
        0,
    )


def _order_selected_ids(
    selected_ids: Sequence[str],
    *,
    question_type_hint: str,
    item_lookup: Dict[str, EvidenceItem],
    row_lookup: Dict[str, Dict[str, Any]],
    slot_priority_families: Optional[Sequence[str]] = None,
    question_keywords: Optional[set[str]] = None,
    question_entities: Optional[List[str]] = None,
    missing_entities: Optional[List[str]] = None,
    selected_source_dist: Optional[Dict[str, int]] = None,
    selected_session_dist: Optional[Dict[str, int]] = None,
    selected_speakers: Optional[set[str]] = None,
) -> List[str]:
    prioritized_families = list(slot_priority_families or [])
    if question_type_hint not in _TARGET_TYPES and not prioritized_families:
        return list(selected_ids)

    remaining = list(selected_ids)
    ordered: List[str] = []
    seen_sources: set[str] = set()
    seen_sessions: set[str] = set()
    seen_speakers: set[str] = set()
    initial_rank = {evidence_id: index for index, evidence_id in enumerate(selected_ids)}
    question_keywords = question_keywords or set()
    question_entities = question_entities or []
    missing_entities = missing_entities or []
    selected_source_dist = selected_source_dist or {}
    selected_session_dist = selected_session_dist or {}
    selected_speakers = selected_speakers or set()

    while remaining:
        ranked = sorted(
            remaining,
            key=lambda evidence_id: (
                sum(
                    1
                    for family in prioritized_families
                    if family in _row_filled_slot_families(
                        row=row_lookup.get(evidence_id),
                        question_keywords=question_keywords,
                        question_entities=question_entities,
                        missing_entities=missing_entities,
                        selected_source_dist=selected_source_dist,
                        selected_session_dist=selected_session_dist,
                        selected_speakers=selected_speakers,
                    )
                ),
                _type_bonus(
                    question_type_hint,
                    item_lookup[evidence_id],
                    row_lookup.get(evidence_id, {}),
                    seen_sources=seen_sources,
                    seen_sessions=seen_sessions,
                    seen_speakers=seen_speakers,
                ),
                _compile_score(row_lookup.get(evidence_id)),
                -initial_rank[evidence_id],
            ),
            reverse=True,
        )
        chosen_id = ranked[0]
        ordered.append(chosen_id)
        remaining.remove(chosen_id)

        row = row_lookup.get(chosen_id, {})
        if row.get("source"):
            seen_sources.add(str(row["source"]))
        if row.get("session_id"):
            seen_sessions.add(str(row["session_id"]))
        for speaker in _item_speakers(item_lookup[chosen_id], row):
            seen_speakers.add(speaker)

    return ordered


def _rebuild_pack(
    compiled_pack: CompiledEvidencePack,
    *,
    selected_ids: Sequence[str],
    presented_ids: Sequence[str],
    item_lookup: Dict[str, EvidenceItem],
    row_lookup: Dict[str, Dict[str, Any]],
) -> CompiledEvidencePack:
    selected_rows: List[Dict[str, Any]] = []
    for rank, evidence_id in enumerate(selected_ids, start=1):
        row = dict(row_lookup[evidence_id])
        row["selected_rank"] = rank
        selected_rows.append(row)

    presented_rows: List[Dict[str, Any]] = []
    for rank, evidence_id in enumerate(presented_ids, start=1):
        row = dict(row_lookup[evidence_id])
        row["presented_rank"] = rank
        row["selected_rank"] = next(
            (selected_rank for selected_rank, selected_id in enumerate(selected_ids, start=1) if selected_id == evidence_id),
            row.get("selected_rank"),
        )
        presented_rows.append(row)

    presented_items = [item_lookup[evidence_id] for evidence_id in presented_ids]
    source_coverage = _count_dist(row_lookup[evidence_id].get("source") for evidence_id in selected_ids)
    session_coverage = sorted(
        {str(row_lookup[evidence_id].get("session_id")) for evidence_id in selected_ids if row_lookup[evidence_id].get("session_id")}
    )

    return replace(
        compiled_pack,
        evidence_items=presented_items,
        source_coverage=source_coverage,
        session_coverage=session_coverage,
        selected_rows=selected_rows,
        presented_rows=presented_rows,
    )


def apply_light_correction(
    compiled_pack: CompiledEvidencePack,
    candidate_pool: Sequence[EvidenceItem],
    validation_result: Dict[str, Any],
    *,
    max_swaps: int = 2,
) -> Tuple[CompiledEvidencePack, Dict[str, Any]]:
    selected_ids, item_lookup, row_lookup = _build_selection_state(compiled_pack, candidate_pool)
    should_trigger, trigger_criteria = _should_trigger_light_correction(
        compiled_pack,
        validation_result,
        selected_ids,
        row_lookup,
    )

    selected_source_dist = dict(validation_result.get("selected_source_dist", {}))
    selected_session_dist = dict(validation_result.get("selected_session_dist", {}))
    selected_speaker_dist = dict(validation_result.get("selected_speaker_dist", {}))
    missing_slot_families = list(validation_result.get("missing_slot_families", []))
    fillable_slots = list(validation_result.get("fillable_slots_in_candidate_pool", []))
    required_slot_families = list(validation_result.get("required_slot_families", []))
    correction_mode = (
        "slot_repair"
        if fillable_slots and int(validation_result.get("swappable_tail_count", 0)) >= 1
        else "structure_rebalance"
    )

    question_keywords = _question_keywords(compiled_pack.question)
    question_entities = _extract_question_entities(compiled_pack.question)
    missing_entities = _selected_missing_entities(
        question_entities=question_entities,
        selected_ids=selected_ids,
        row_lookup=row_lookup,
    )
    selected_speakers = set(selected_speaker_dist)
    stable_required_families = [
        family for family in required_slot_families if family not in missing_slot_families
    ]

    correction_meta: Dict[str, Any] = {
        "enabled": True,
        "triggered": False,
        "correction_mode": correction_mode,
        "trigger_criteria": trigger_criteria,
        "applied_actions": [],
        "swap_count": 0,
        "swapped_in_ids": [],
        "swapped_out_ids": [],
        "missing_slot_families": missing_slot_families,
        "fillable_slots_in_candidate_pool": fillable_slots,
        "chosen_fill_slots": [],
        "protected_evidence_ids": [],
        "candidate_injection_scores": [],
        "replace_cost_scores": [],
        "effective_swaps": [],
        "pre_source_dist": selected_source_dist,
        "pre_session_dist": selected_session_dist,
        "pre_speaker_dist": selected_speaker_dist,
        "post_source_dist": selected_source_dist,
        "post_session_dist": selected_session_dist,
        "post_speaker_dist": selected_speaker_dist,
    }
    if not should_trigger:
        return compiled_pack, correction_meta

    token_budget = int(compiled_pack.truncation_meta.get("target_token_budget", 0))
    current_token_total = _current_token_total(selected_ids, row_lookup)
    selected_id_set = set(selected_ids)
    protected_ids = _build_protected_ids(
        selected_ids=selected_ids,
        row_lookup=row_lookup,
        stable_required_families=stable_required_families,
        question_keywords=question_keywords,
        question_entities=question_entities,
        missing_entities=missing_entities,
        selected_source_dist=selected_source_dist,
        selected_session_dist=selected_session_dist,
        selected_speakers=selected_speakers,
    )
    correction_meta["protected_evidence_ids"] = list(protected_ids)
    dominant_source = _dominant_key(selected_source_dist)
    dominant_session = _dominant_key(selected_session_dist)
    issues = set(validation_result.get("issues", []))

    applied_actions: List[str] = []
    swaps: List[Dict[str, Any]] = []
    chosen_fill_slots: List[str] = []

    if correction_mode == "slot_repair":
        candidate_score_rows: List[Tuple[float, int, float, str, List[str]]] = []
        for evidence_id in row_lookup:
            if evidence_id in selected_id_set:
                continue
            score, filled_slots = _score_correction_candidate(
                evidence_id=evidence_id,
                row_lookup=row_lookup,
                question_keywords=question_keywords,
                question_entities=question_entities,
                missing_entities=missing_entities,
                missing_slot_families=fillable_slots,
                selected_ids=selected_ids,
                selected_source_dist=selected_source_dist,
                selected_session_dist=selected_session_dist,
                selected_speakers=selected_speakers,
            )
            if not filled_slots:
                continue
            candidate_score_rows.append((score, len(filled_slots), _compile_score(row_lookup.get(evidence_id)), evidence_id, filled_slots))

        candidate_score_rows.sort(reverse=True)
        correction_meta["candidate_injection_scores"] = [
            {
                "evidence_id": evidence_id,
                "score": float(score),
                "filled_slots": list(filled_slots),
            }
            for score, _, _, evidence_id, filled_slots in candidate_score_rows[:8]
        ]

        covered_slots: set[str] = set()
        for score, _, _, candidate_id, filled_slots in candidate_score_rows:
            if len(swaps) >= max_swaps:
                break
            useful_slots = [slot for slot in filled_slots if slot not in covered_slots]
            if not useful_slots and swaps:
                continue

            replace_cost_rows: List[Tuple[float, str]] = []
            for evidence_id in selected_ids:
                if evidence_id in protected_ids:
                    continue
                replace_cost = _score_replace_cost(
                    evidence_id=evidence_id,
                    selected_ids=selected_ids,
                    row_lookup=row_lookup,
                    dominant_source=dominant_source,
                    dominant_session=dominant_session,
                    stable_required_families=stable_required_families,
                    question_keywords=question_keywords,
                    question_entities=question_entities,
                    missing_entities=missing_entities,
                    selected_source_dist=selected_source_dist,
                    selected_session_dist=selected_session_dist,
                    selected_speakers=selected_speakers,
                )
                replace_cost_rows.append((replace_cost, evidence_id))

            replace_cost_rows.sort(reverse=True)
            if not correction_meta["replace_cost_scores"]:
                correction_meta["replace_cost_scores"] = [
                    {"evidence_id": evidence_id, "score": float(cost)}
                    for cost, evidence_id in replace_cost_rows[:8]
                ]

            victim_candidates = [evidence_id for _, evidence_id in replace_cost_rows]
            swap_result = _apply_swap(
                selected_ids=selected_ids,
                current_token_total=current_token_total,
                row_lookup=row_lookup,
                candidate_id=candidate_id,
                victim_candidates=victim_candidates,
                selected_id_set=selected_id_set,
                protected_ids=protected_ids,
                token_budget=token_budget,
                score_slack=0.55,
                candidate_priority=score,
            )
            if not swap_result:
                continue

            current_token_total = int(swap_result["new_token_total"])
            swap_result["filled_slots"] = useful_slots or filled_slots
            swap_result["candidate_score"] = float(score)
            swaps.append(swap_result)
            chosen_fill_slots.extend(swap_result["filled_slots"])
            covered_slots.update(swap_result["filled_slots"])
            applied_actions.append("slot_repair")

    if correction_mode == "structure_rebalance" and len(swaps) < max_swaps and "source_monoculture" in issues:
        candidate_id = _find_source_rebalance_candidate(
            selected_id_set=selected_id_set,
            row_lookup=row_lookup,
            dominant_source=dominant_source,
        )
        if candidate_id:
            victim_candidates = _eligible_victim_ids(
                selected_ids,
                row_lookup,
                protected_ids=protected_ids,
                dominant_source=dominant_source,
            )
            swap_result = _apply_swap(
                selected_ids=selected_ids,
                current_token_total=current_token_total,
                row_lookup=row_lookup,
                candidate_id=candidate_id,
                victim_candidates=victim_candidates,
                selected_id_set=selected_id_set,
                protected_ids=protected_ids,
                token_budget=token_budget,
                score_slack=0.35,
            )
            if swap_result:
                current_token_total = int(swap_result["new_token_total"])
                swaps.append(swap_result)
                applied_actions.append("source_rebalance")

    if (
        correction_mode == "structure_rebalance"
        and
        len(swaps) < max_swaps
        and compiled_pack.question_type_hint in _TARGET_TYPES
        and ("session_monoculture" in issues or "low_session_spread" in issues)
    ):
        selected_sessions = {
            str(row_lookup[evidence_id].get("session_id"))
            for evidence_id in selected_ids
            if row_lookup[evidence_id].get("session_id")
        }
        candidate_id = _find_session_rebalance_candidate(
            selected_id_set=selected_id_set,
            selected_sessions=selected_sessions,
            row_lookup=row_lookup,
        )
        if candidate_id:
            victim_candidates = _eligible_victim_ids(
                selected_ids,
                row_lookup,
                protected_ids=protected_ids,
                dominant_session=dominant_session,
            )
            swap_result = _apply_swap(
                selected_ids=selected_ids,
                current_token_total=current_token_total,
                row_lookup=row_lookup,
                candidate_id=candidate_id,
                victim_candidates=victim_candidates,
                selected_id_set=selected_id_set,
                protected_ids=protected_ids,
                token_budget=token_budget,
                score_slack=0.45,
            )
            if swap_result:
                current_token_total = int(swap_result["new_token_total"])
                swaps.append(swap_result)
                applied_actions.append("session_rebalance")

    presented_ids = _order_selected_ids(
        selected_ids,
        question_type_hint=compiled_pack.question_type_hint,
        item_lookup=item_lookup,
        row_lookup=row_lookup,
        slot_priority_families=chosen_fill_slots or missing_slot_families,
        question_keywords=question_keywords,
        question_entities=question_entities,
        missing_entities=missing_entities,
        selected_source_dist=selected_source_dist,
        selected_session_dist=selected_session_dist,
        selected_speakers=selected_speakers,
    )
    if presented_ids != list(selected_ids):
        applied_actions.append("slot_aware_ordering")

    if not swaps and presented_ids == list(selected_ids):
        return compiled_pack, correction_meta

    corrected_pack = _rebuild_pack(
        compiled_pack,
        selected_ids=selected_ids,
        presented_ids=presented_ids,
        item_lookup=item_lookup,
        row_lookup=row_lookup,
    )
    post_source_dist = _count_dist(row_lookup[evidence_id].get("source") for evidence_id in selected_ids)
    post_session_dist = _count_dist(row_lookup[evidence_id].get("session_id") for evidence_id in selected_ids)
    post_speaker_dist = _speaker_dist(selected_ids, item_lookup, row_lookup)

    correction_meta.update(
        {
            "triggered": True,
            "applied_actions": applied_actions,
            "swap_count": len(swaps),
            "chosen_fill_slots": chosen_fill_slots,
            "swapped_in_ids": [str(item["candidate_id"]) for item in swaps],
            "swapped_out_ids": [str(item["victim_id"]) for item in swaps],
            "effective_swaps": [
                {
                    "candidate_id": str(item["candidate_id"]),
                    "victim_id": str(item["victim_id"]),
                    "filled_slots": list(item.get("filled_slots", [])),
                    "candidate_score": float(item.get("candidate_score", 0.0)),
                }
                for item in swaps
            ],
            "post_source_dist": post_source_dist,
            "post_session_dist": post_session_dist,
            "post_speaker_dist": post_speaker_dist,
        }
    )
    return corrected_pack, correction_meta
