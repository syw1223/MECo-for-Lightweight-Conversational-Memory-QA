from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Dict, Iterable, List, Optional

from compiler import CompiledEvidencePack
from evidence_schema import EvidenceItem
from question_schema import (
    QUESTION_TYPE_TO_SLOT_WEIGHTS,
    SLOT_FAMILIES,
    get_question_schema,
    resolve_required_slot_families,
    resolve_required_slots,
)


_TOKEN_PATTERN = re.compile(r"\b\w+\b")
_DATE_PATTERN = re.compile(
    r"\b(?:\d{1,2}\s+[A-Z][a-z]+(?:\s+\d{4})?|\d{4}|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|January|February|March|April|May|June|July|August|September|October|November|December)\b"
)
_MONTH_OR_SEASON_PATTERN = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december|spring|summer|fall|autumn|winter)\b",
    re.IGNORECASE,
)
_RELATIVE_PATTERN = re.compile(
    r"\b(before|after|ago|earlier|later|prior|following|since|week before|month before|day before)\b",
    re.IGNORECASE,
)
_VALUE_PATTERN = re.compile(
    r"\b\d+\b|\"[^\"]+\"|'[^']+'|\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b"
)
_GENERIC_VALUE_PATTERN = re.compile(
    r"\b(home country|hometown|country|someone|something|somewhere|stuff|things?)\b",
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
_SLOT_FAMILY_BY_SLOT = {
    "direct_support": "direct_support",
    "target_value_anchor": "exact_value",
    "target_event": "direct_support",
    "time_anchor": "time_anchor",
    "relative_relation": "relative_relation",
    "bridge_fact": "bridge",
    "target_fact": "direct_support",
    "side_a_support": "counterpart",
    "side_b_support": "counterpart",
    "shared_support": "shared_attribute",
}
_BRIDGE_PATTERN = re.compile(
    r"\b(because|based on|through|via|led to|lead to|caused|from .+ to|so that|which helped)\b",
    re.IGNORECASE,
)
_VALUE_BEARING_PATTERN = re.compile(
    r"\b(is|was|were|are|named|called|bought|buy|cooked|cook|watched|watch|recommended|recommend|researched|research|works? at|lives? in|went to|visited|showed|shared)\b",
    re.IGNORECASE,
)
_COMPARISON_PATTERN = re.compile(
    r"\b(both|common|similar|same|shared|difference|compare)\b",
    re.IGNORECASE,
)
_TEMPORAL_CUE_WORDS = {
    "when",
    "before",
    "after",
    "earlier",
    "later",
    "during",
    "week",
    "weekend",
    "month",
    "day",
    "year",
    "date",
    "time",
    "summer",
    "winter",
    "spring",
    "fall",
    "autumn",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
}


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


def _iter_speaker_names(item: EvidenceItem) -> List[str]:
    speakers: List[str] = []
    if item.speaker_name:
        speakers.append(item.speaker_name)
    extra_speakers = item.metadata.get("speaker_names")
    if isinstance(extra_speakers, list):
        for speaker in extra_speakers:
            if isinstance(speaker, str) and speaker and speaker not in speakers:
                speakers.append(speaker)
    return speakers


def _count_dist(values: Iterable[Optional[str]]) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for value in values:
        if value:
            counter[str(value)] += 1
    return dict(counter)


def _count_speaker_dist(items: List[EvidenceItem]) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for item in items:
        for speaker in _iter_speaker_names(item):
            counter[speaker] += 1
    return dict(counter)


def _count_candidate_field(candidate_rows: List[Dict[str, Any]], field: str) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for row in candidate_rows:
        value = row.get(field)
        if value:
            counter[str(value)] += 1
    return dict(counter)


def _count_candidate_speakers(candidate_rows: List[Dict[str, Any]]) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for row in candidate_rows:
        row_speakers: List[str] = []
        speaker = row.get("speaker_name")
        if speaker:
            row_speakers.append(str(speaker))
        speaker_names = row.get("speaker_names")
        if isinstance(speaker_names, list):
            for speaker_name in speaker_names:
                if isinstance(speaker_name, str) and speaker_name and speaker_name not in row_speakers:
                    row_speakers.append(speaker_name)
        for row_speaker in row_speakers:
            counter[row_speaker] += 1
    return dict(counter)


def _dominant_share(counts: Dict[str, int]) -> float:
    if not counts:
        return 0.0
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    return max(counts.values()) / total


def _entropy(counts: Dict[str, int]) -> float:
    if not counts:
        return 0.0
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    score = 0.0
    for value in counts.values():
        if value <= 0:
            continue
        ratio = value / total
        score -= ratio * math.log(ratio, 2)
    return score


def _extract_question_entities(question: str) -> List[str]:
    entities: List[str] = []
    for token in _QUESTION_ENTITY_PATTERN.findall(question):
        if token in _QUESTION_WORDS:
            continue
        if token not in entities:
            entities.append(token)
    return entities


def _support_overlap(question_tokens: set[str], item: EvidenceItem) -> float:
    content_tokens = _content_tokens(item.content)
    if not question_tokens or not content_tokens:
        return 0.0
    return len(question_tokens & content_tokens) / max(1, len(question_tokens))


def _has_time_anchor(item: EvidenceItem) -> bool:
    return bool(item.time_stamp) or bool(_DATE_PATTERN.search(item.content))


def _has_value_anchor(item: EvidenceItem) -> bool:
    return bool(item.time_stamp) or bool(_VALUE_PATTERN.search(item.content))


def _row_preview(row: Dict[str, Any]) -> str:
    return str(row.get("content_preview", "") or "")


def _row_tokens(row: Dict[str, Any]) -> set[str]:
    return _content_tokens(_row_preview(row))


def _row_overlap(question_tokens: set[str], row: Dict[str, Any]) -> float:
    row_tokens = _row_tokens(row)
    if not question_tokens or not row_tokens:
        return 0.0
    return len(question_tokens & row_tokens) / max(1, len(question_tokens))


def _row_has_time_anchor(row: Dict[str, Any]) -> bool:
    preview = _row_preview(row)
    return bool(row.get("time_stamp")) or bool(_DATE_PATTERN.search(preview))


def _row_has_relative_relation(row: Dict[str, Any]) -> bool:
    return bool(_RELATIVE_PATTERN.search(_row_preview(row))) or bool(row.get("time_stamp"))


def _row_has_value_anchor(row: Dict[str, Any]) -> bool:
    preview = _row_preview(row)
    return bool(row.get("time_stamp")) or bool(_VALUE_PATTERN.search(preview))


def _question_time_cues(question: str) -> set[str]:
    lowered = question.lower()
    cues = {match.group(0).lower() for match in _MONTH_OR_SEASON_PATTERN.finditer(question)}
    cues.update(token for token in _tokenize(lowered) if token.isdigit() and len(token) == 4)
    if "during" in lowered:
        cues.add("during")
    if "weekend" in lowered:
        cues.add("weekend")
    return cues


def _event_focus_tokens(question_tokens: set[str]) -> set[str]:
    return {
        token
        for token in question_tokens
        if token not in _TEMPORAL_CUE_WORDS and token not in _STOPWORDS
    }


def _time_cue_match(text: str, question_time_cues: set[str]) -> bool:
    if not question_time_cues:
        return False
    lowered = text.lower()
    return any(cue in lowered for cue in question_time_cues)


def _focus_overlap(focus_tokens: set[str], content_tokens: set[str]) -> float:
    if not focus_tokens or not content_tokens:
        return 0.0
    return len(focus_tokens & content_tokens) / max(1, len(focus_tokens))


def _question_subject_tokens(question_tokens: set[str]) -> set[str]:
    return {
        token
        for token in question_tokens
        if token not in _STOPWORDS and token not in {"many", "kind", "type", "name", "city", "town"}
    }


def _sort_selected_rows(selected_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        (dict(row) for row in selected_rows),
        key=lambda row: int(row.get("selected_rank") or 10 ** 9),
    )


def _top_selected_rows(selected_rows: List[Dict[str, Any]], *, limit: int = 6) -> List[Dict[str, Any]]:
    return _sort_selected_rows(selected_rows)[:limit]


def _value_focus_profile(question: str) -> Dict[str, bool]:
    lowered = question.lower()
    return {
        "where": lowered.startswith("where ") or " where " in lowered,
        "who": lowered.startswith("who ") or " who " in lowered or "whose" in lowered,
    }


def _strength_label(*, strong: bool, weak: bool) -> str:
    if strong:
        return "strong"
    if weak:
        return "weak"
    return "none"


def _strength_bool(label: str, *, allow_weak: bool = False) -> bool:
    if label == "strong":
        return True
    if allow_weak and label == "weak":
        return True
    return False


def _item_exact_value_strength(question: str, question_tokens: set[str], item: EvidenceItem) -> str:
    overlap = _support_overlap(question_tokens, item)
    content = item.content
    has_anchor = _has_value_anchor(item)
    has_value_bearing = bool(_VALUE_BEARING_PATTERN.search(content))
    question_subject_tokens = _question_subject_tokens(question_tokens)
    subject_overlap = len(question_subject_tokens & _item_tokens(item))
    profile = _value_focus_profile(question)

    strong = overlap >= 0.10 and has_anchor and has_value_bearing and not bool(_GENERIC_VALUE_PATTERN.search(content))
    weak = overlap >= 0.05 and (has_anchor or has_value_bearing)
    if profile["who"]:
        strong = strong or (bool(_VALUE_PATTERN.search(content)) and subject_overlap >= 1)
        weak = weak or bool(_VALUE_PATTERN.search(content))
    return _strength_label(strong=strong, weak=weak)


def _row_exact_value_strength(question: str, question_tokens: set[str], row: Dict[str, Any]) -> str:
    overlap = _row_overlap(question_tokens, row)
    has_anchor = _row_has_value_anchor(row)
    preview = _row_preview(row)
    has_value_bearing = bool(_VALUE_BEARING_PATTERN.search(preview))
    question_subject_tokens = _question_subject_tokens(question_tokens)
    subject_overlap = len(question_subject_tokens & _row_tokens(row))
    profile = _value_focus_profile(question)

    strong = overlap >= 0.08 and has_anchor and has_value_bearing and not bool(_GENERIC_VALUE_PATTERN.search(preview))
    weak = overlap >= 0.04 and (has_anchor or has_value_bearing)
    if profile["who"]:
        strong = strong or (bool(_VALUE_PATTERN.search(preview)) and subject_overlap >= 1)
        weak = weak or bool(_VALUE_PATTERN.search(preview))
    return _strength_label(strong=strong, weak=weak)


def _item_time_anchor_strength(question: str, question_tokens: set[str], item: EvidenceItem) -> str:
    overlap = _support_overlap(question_tokens, item)
    has_anchor = _has_time_anchor(item)
    has_relative = bool(_RELATIVE_PATTERN.search(item.content))
    content_tokens = _item_tokens(item)
    event_overlap = _focus_overlap(_event_focus_tokens(question_tokens), content_tokens)
    cue_match = _time_cue_match(item.content, _question_time_cues(question))
    strong = event_overlap >= 0.20 and has_anchor and (cue_match or has_relative)
    weak = overlap >= 0.03 and has_anchor and (event_overlap >= 0.10 or cue_match or has_relative)
    return _strength_label(strong=strong, weak=weak)


def _row_time_anchor_strength(question: str, question_tokens: set[str], row: Dict[str, Any]) -> str:
    overlap = _row_overlap(question_tokens, row)
    has_anchor = _row_has_time_anchor(row)
    has_relative = _row_has_relative_relation(row)
    row_tokens = _row_tokens(row)
    event_overlap = _focus_overlap(_event_focus_tokens(question_tokens), row_tokens)
    cue_match = _time_cue_match(_row_preview(row), _question_time_cues(question))
    strong = event_overlap >= 0.18 and has_anchor and (cue_match or has_relative)
    weak = overlap >= 0.03 and has_anchor and (event_overlap >= 0.08 or cue_match or has_relative)
    return _strength_label(strong=strong, weak=weak)


def _item_relative_strength(question: str, question_tokens: set[str], item: EvidenceItem) -> str:
    overlap = _support_overlap(question_tokens, item)
    has_relative = bool(_RELATIVE_PATTERN.search(item.content))
    event_overlap = _focus_overlap(_event_focus_tokens(question_tokens), _item_tokens(item))
    cue_match = _time_cue_match(item.content, _question_time_cues(question))
    strong = has_relative and event_overlap >= 0.14 and cue_match
    weak = overlap >= 0.03 and (has_relative or (_has_time_anchor(item) and cue_match))
    return _strength_label(strong=strong, weak=weak)


def _row_relative_strength(question: str, question_tokens: set[str], row: Dict[str, Any]) -> str:
    overlap = _row_overlap(question_tokens, row)
    has_relative = _row_has_relative_relation(row)
    event_overlap = _focus_overlap(_event_focus_tokens(question_tokens), _row_tokens(row))
    cue_match = _time_cue_match(_row_preview(row), _question_time_cues(question))
    strong = has_relative and event_overlap >= 0.12 and cue_match
    weak = overlap >= 0.03 and (has_relative or cue_match)
    return _strength_label(strong=strong, weak=weak)


def _item_direct_support_strength(question_tokens: set[str], item: EvidenceItem) -> str:
    overlap = _support_overlap(question_tokens, item)
    strong = overlap >= 0.18
    weak = overlap >= 0.10
    return _strength_label(strong=strong, weak=weak)


def _row_direct_support_strength(question_tokens: set[str], row: Dict[str, Any]) -> str:
    overlap = _row_overlap(question_tokens, row)
    strong = overlap >= 0.14
    weak = overlap >= 0.08
    return _strength_label(strong=strong, weak=weak)


def _item_tokens(item: EvidenceItem) -> set[str]:
    return _content_tokens(item.content)


def _item_entities(item: EvidenceItem) -> List[str]:
    entities: List[str] = []
    for speaker in _iter_speaker_names(item):
        if speaker not in entities:
            entities.append(speaker)
    for token in _QUESTION_ENTITY_PATTERN.findall(item.content):
        if token in _QUESTION_WORDS:
            continue
        if token not in entities:
            entities.append(token)
    return entities


def _row_speakers(row: Dict[str, Any]) -> List[str]:
    speakers: List[str] = []
    speaker = row.get("speaker_name")
    if isinstance(speaker, str) and speaker:
        speakers.append(speaker)
    speaker_names = row.get("speaker_names")
    if isinstance(speaker_names, list):
        for value in speaker_names:
            if isinstance(value, str) and value and value not in speakers:
                speakers.append(value)
    return speakers


def _row_entities(row: Dict[str, Any]) -> List[str]:
    entities: List[str] = []
    for speaker in _row_speakers(row):
        if speaker not in entities:
            entities.append(speaker)
    entity_list = row.get("entity_list")
    if isinstance(entity_list, list):
        for entity in entity_list:
            if isinstance(entity, str) and entity and entity not in entities:
                entities.append(entity)
    return entities


def _has_entity_match(entities: List[str], text: str, speakers: List[str]) -> bool:
    lowered_text = text.lower()
    lowered_speakers = {speaker.lower() for speaker in speakers}
    for entity in entities:
        lowered = entity.lower()
        if lowered in lowered_text or lowered in lowered_speakers:
            return True
    return False


def _missing_question_entities(
    question_entities: List[str],
    seen_entities: List[str],
    seen_speakers: List[str],
) -> List[str]:
    seen_text = " ".join(seen_entities).lower()
    seen_speaker_set = {speaker.lower() for speaker in seen_speakers}
    missing: List[str] = []
    for entity in question_entities:
        lowered = entity.lower()
        if lowered in seen_text or lowered in seen_speaker_set:
            continue
        missing.append(entity)
    return missing


def _counterpart_hit(
    *,
    question_entities: List[str],
    items: List[EvidenceItem],
) -> str:
    if len(question_entities) >= 2:
        missing = _missing_question_entities(
            question_entities,
            [entity for item in items for entity in _item_entities(item)],
            [speaker for item in items for speaker in _iter_speaker_names(item)],
        )
        strong = not missing
        weak = len(missing) < len(question_entities)
        return _strength_label(strong=strong, weak=weak)
    speaker_count = len(_count_speaker_dist(items))
    return _strength_label(strong=speaker_count >= 2, weak=speaker_count >= 1)


def _row_supports_counterpart(
    *,
    row: Dict[str, Any],
    question_entities: List[str],
    missing_entities: List[str],
    question_tokens: set[str],
) -> str:
    if _row_overlap(question_tokens, row) < 0.04:
        return "none"
    preview = _row_preview(row)
    row_speakers = _row_speakers(row)
    row_entities = _row_entities(row)
    if missing_entities:
        strong = _has_entity_match(missing_entities, preview, row_speakers) or any(
            entity in missing_entities for entity in row_entities
        )
        weak = strong or bool(row_speakers or row_entities)
        return _strength_label(strong=strong, weak=weak)
    strong = bool(row_speakers or row_entities) and (
        len(row_speakers) >= 2 or len(row_entities) >= 2 or bool(question_entities)
    )
    weak = strong or bool(row_speakers or row_entities)
    return _strength_label(strong=strong, weak=weak)


def _shared_attribute_hit(
    *,
    question_tokens: set[str],
    items: List[EvidenceItem],
) -> str:
    overlap_items = [
        item
        for item in items
        if _support_overlap(question_tokens, item) >= 0.08
    ]
    if len(overlap_items) < 2:
        return "none"
    shared_tokens = _item_tokens(overlap_items[0]) - question_tokens
    for item in overlap_items[1:]:
        shared_tokens &= (_item_tokens(item) - question_tokens)
    strong = bool(shared_tokens)
    weak = strong or len(_count_speaker_dist(overlap_items)) >= 2 or len(overlap_items) >= 2
    return _strength_label(strong=strong, weak=weak)


def _row_supports_shared_attribute(
    *,
    row: Dict[str, Any],
    question_tokens: set[str],
) -> str:
    overlap = _row_overlap(question_tokens, row)
    strong = overlap >= 0.08 and bool(_row_entities(row) or _row_speakers(row)) and bool(
        _COMPARISON_PATTERN.search(_row_preview(row))
    )
    weak = overlap >= 0.05 and bool(_row_entities(row) or _row_speakers(row))
    return _strength_label(strong=strong, weak=weak)


def _bridge_hit(
    *,
    question_tokens: set[str],
    question_entities: List[str],
    items: List[EvidenceItem],
) -> str:
    bridge_items = [
        item
        for item in items
        if _support_overlap(question_tokens, item) >= 0.08
    ]
    if not bridge_items:
        return "none"

    bridge_like_items = [
        item
        for item in bridge_items
        if _BRIDGE_PATTERN.search(item.content)
        or any(entity not in question_entities for entity in _item_entities(item))
    ]
    if len(bridge_like_items) < 2:
        weak = any(
            _support_overlap(question_tokens, item) >= 0.06 and (
                _BRIDGE_PATTERN.search(item.content)
                or any(entity not in question_entities for entity in _item_entities(item))
            )
            for item in items
        )
        return _strength_label(strong=False, weak=weak)

    session_count = len({item.session_id for item in bridge_like_items if item.session_id})
    source_count = len({item.source for item in bridge_like_items if item.source})
    non_question_entities = {
        entity
        for item in bridge_like_items
        for entity in _item_entities(item)
        if entity not in question_entities
    }
    strong = (
        session_count >= 2
        or source_count >= 2
        or len(non_question_entities) >= 2
        or any(_BRIDGE_PATTERN.search(item.content) for item in bridge_like_items)
    )
    weak = strong or len(bridge_like_items) >= 1
    return _strength_label(strong=strong, weak=weak)


def _row_supports_bridge(
    *,
    row: Dict[str, Any],
    question_tokens: set[str],
    selected_source_dist: Dict[str, int],
    selected_session_dist: Dict[str, int],
    question_entities: List[str],
) -> str:
    overlap = _row_overlap(question_tokens, row)
    if overlap < 0.04:
        return "none"
    row_entities = _row_entities(row)
    non_question_entities = [entity for entity in row_entities if entity not in question_entities]
    strong = (
        (overlap >= 0.08 and bool(_BRIDGE_PATTERN.search(_row_preview(row))))
        or (overlap >= 0.08 and row.get("source") and row.get("source") not in selected_source_dist)
        or (overlap >= 0.08 and row.get("session_id") and row.get("session_id") not in selected_session_dist)
        or (overlap >= 0.08 and len(non_question_entities) >= 1)
    )
    weak = strong or bool(non_question_entities) or bool(
        question_entities and _has_entity_match(question_entities, _row_preview(row), _row_speakers(row))
    )
    return _strength_label(strong=strong, weak=weak)


def _build_slot_signals(
    *,
    question: str,
    question_type_hint: str,
    question_tokens: set[str],
    question_entities: List[str],
    selected_items: List[EvidenceItem],
    selected_rows: List[Dict[str, Any]],
    candidate_rows: List[Dict[str, Any]],
    selected_source_dist: Dict[str, int],
    selected_session_dist: Dict[str, int],
) -> Dict[str, Dict[str, Any]]:
    selected_counterpart_strength = _counterpart_hit(
        question_entities=question_entities,
        items=selected_items,
    )
    missing_entities = _missing_question_entities(
        question_entities,
        [entity for item in selected_items for entity in _item_entities(item)],
        [speaker for item in selected_items for speaker in _iter_speaker_names(item)],
    )

    required_families = set(
        resolve_required_slot_families(question, question_type_hint=question_type_hint)
    )
    candidate_rows_unselected = [
        row for row in candidate_rows if row.get("selected_rank") is None
    ]
    focus_selected_rows = _top_selected_rows(selected_rows, limit=6)

    slot_signals: Dict[str, Dict[str, Any]] = {}
    for family in SLOT_FAMILIES:
        slot_signals[family] = {
            "required": family in required_families,
            "selected_hit": False,
            "candidate_hit": False,
            "selected_hit_strength": "none",
            "candidate_hit_strength": "none",
        }

    selected_direct_strength = max(
        (_item_direct_support_strength(question_tokens, item) for item in selected_items),
        default="none",
        key=lambda value: {"none": 0, "weak": 1, "strong": 2}[value],
    )
    candidate_direct_strength = max(
        (_row_direct_support_strength(question_tokens, row) for row in candidate_rows_unselected),
        default="none",
        key=lambda value: {"none": 0, "weak": 1, "strong": 2}[value],
    )
    slot_signals["direct_support"]["selected_hit_strength"] = selected_direct_strength
    slot_signals["direct_support"]["candidate_hit_strength"] = candidate_direct_strength
    slot_signals["direct_support"]["selected_hit"] = _strength_bool(selected_direct_strength)
    slot_signals["direct_support"]["candidate_hit"] = _strength_bool(candidate_direct_strength, allow_weak=True)

    selected_exact_strength = max(
        (_row_exact_value_strength(question, question_tokens, row) for row in focus_selected_rows),
        default="none",
        key=lambda value: {"none": 0, "weak": 1, "strong": 2}[value],
    )
    candidate_exact_strength = max(
        (_row_exact_value_strength(question, question_tokens, row) for row in candidate_rows_unselected),
        default="none",
        key=lambda value: {"none": 0, "weak": 1, "strong": 2}[value],
    )
    slot_signals["exact_value"]["selected_hit_strength"] = selected_exact_strength
    slot_signals["exact_value"]["candidate_hit_strength"] = candidate_exact_strength
    slot_signals["exact_value"]["selected_hit"] = _strength_bool(selected_exact_strength)
    slot_signals["exact_value"]["candidate_hit"] = _strength_bool(candidate_exact_strength, allow_weak=True)

    selected_time_strength = max(
        (_row_time_anchor_strength(question, question_tokens, row) for row in focus_selected_rows),
        default="none",
        key=lambda value: {"none": 0, "weak": 1, "strong": 2}[value],
    )
    candidate_time_strength = max(
        (_row_time_anchor_strength(question, question_tokens, row) for row in candidate_rows_unselected),
        default="none",
        key=lambda value: {"none": 0, "weak": 1, "strong": 2}[value],
    )
    slot_signals["time_anchor"]["selected_hit_strength"] = selected_time_strength
    slot_signals["time_anchor"]["candidate_hit_strength"] = candidate_time_strength
    slot_signals["time_anchor"]["selected_hit"] = _strength_bool(selected_time_strength)
    slot_signals["time_anchor"]["candidate_hit"] = _strength_bool(candidate_time_strength, allow_weak=True)

    selected_relative_strength = max(
        (_row_relative_strength(question, question_tokens, row) for row in focus_selected_rows),
        default="none",
        key=lambda value: {"none": 0, "weak": 1, "strong": 2}[value],
    )
    candidate_relative_strength = max(
        (_row_relative_strength(question, question_tokens, row) for row in candidate_rows_unselected),
        default="none",
        key=lambda value: {"none": 0, "weak": 1, "strong": 2}[value],
    )
    slot_signals["relative_relation"]["selected_hit_strength"] = selected_relative_strength
    slot_signals["relative_relation"]["candidate_hit_strength"] = candidate_relative_strength
    slot_signals["relative_relation"]["selected_hit"] = _strength_bool(selected_relative_strength)
    slot_signals["relative_relation"]["candidate_hit"] = _strength_bool(candidate_relative_strength, allow_weak=True)

    bridge_selected_strength = _bridge_hit(
        question_tokens=question_tokens,
        question_entities=question_entities,
        items=selected_items[:8],
    )
    bridge_candidate_strength = max(
        (
            _row_supports_bridge(
                row=row,
                question_tokens=question_tokens,
                selected_source_dist=selected_source_dist,
                selected_session_dist=selected_session_dist,
                question_entities=question_entities,
            )
            for row in candidate_rows_unselected
        ),
        default="none",
        key=lambda value: {"none": 0, "weak": 1, "strong": 2}[value],
    )
    slot_signals["bridge"]["selected_hit_strength"] = bridge_selected_strength
    slot_signals["bridge"]["candidate_hit_strength"] = bridge_candidate_strength
    slot_signals["bridge"]["selected_hit"] = _strength_bool(bridge_selected_strength)
    slot_signals["bridge"]["candidate_hit"] = _strength_bool(bridge_candidate_strength, allow_weak=True)

    counterpart_candidate_strength = max(
        (
            _row_supports_counterpart(
                row=row,
                question_entities=question_entities,
                missing_entities=missing_entities,
                question_tokens=question_tokens,
            )
            for row in candidate_rows_unselected
        ),
        default="none",
        key=lambda value: {"none": 0, "weak": 1, "strong": 2}[value],
    )
    slot_signals["counterpart"]["selected_hit_strength"] = selected_counterpart_strength
    slot_signals["counterpart"]["candidate_hit_strength"] = counterpart_candidate_strength
    slot_signals["counterpart"]["selected_hit"] = _strength_bool(selected_counterpart_strength)
    slot_signals["counterpart"]["candidate_hit"] = _strength_bool(counterpart_candidate_strength, allow_weak=True)

    shared_selected_strength = _shared_attribute_hit(
        question_tokens=question_tokens,
        items=selected_items,
    )
    shared_candidate_strength = max(
        (
            _row_supports_shared_attribute(
                row=row,
                question_tokens=question_tokens,
            )
            for row in candidate_rows_unselected
        ),
        default="none",
        key=lambda value: {"none": 0, "weak": 1, "strong": 2}[value],
    )
    slot_signals["shared_attribute"]["selected_hit_strength"] = shared_selected_strength
    slot_signals["shared_attribute"]["candidate_hit_strength"] = shared_candidate_strength
    slot_signals["shared_attribute"]["selected_hit"] = _strength_bool(shared_selected_strength)
    slot_signals["shared_attribute"]["candidate_hit"] = _strength_bool(shared_candidate_strength, allow_weak=True)

    return slot_signals


def _high_overlap_items(question_tokens: set[str], items: List[EvidenceItem], threshold: float) -> List[EvidenceItem]:
    return [item for item in items if _support_overlap(question_tokens, item) >= threshold]


def _has_relevant_support(question_tokens: set[str], items: List[EvidenceItem], threshold: float = 0.18) -> bool:
    return any(_support_overlap(question_tokens, item) >= threshold for item in items)


def _slot_status(
    question: str,
    question_tokens: set[str],
    selected_items: List[EvidenceItem],
) -> Dict[str, bool]:
    question_entities = _extract_question_entities(question)
    high_overlap_items = _high_overlap_items(question_tokens, selected_items, threshold=0.18)
    medium_overlap_items = _high_overlap_items(question_tokens, selected_items, threshold=0.10)

    side_a_ok = False
    side_b_ok = False
    if len(question_entities) >= 2:
        side_a_ok = any(
            question_entities[0] in item.content or question_entities[0] in _iter_speaker_names(item)
            for item in selected_items
        )
        side_b_ok = any(
            question_entities[1] in item.content or question_entities[1] in _iter_speaker_names(item)
            for item in selected_items
        )
    else:
        speaker_dist = _count_speaker_dist(selected_items)
        side_a_ok = len(speaker_dist) >= 1
        side_b_ok = len(speaker_dist) >= 2

    bridge_sessions = {item.session_id for item in medium_overlap_items if item.session_id}
    bridge_sources = {item.source for item in medium_overlap_items if item.source}
    bridge_speakers = {
        speaker
        for item in medium_overlap_items
        for speaker in _iter_speaker_names(item)
    }

    return {
        "direct_support": bool(high_overlap_items),
        "target_value_anchor": any(_has_value_anchor(item) for item in medium_overlap_items),
        "target_event": bool(high_overlap_items),
        "time_anchor": any(_has_time_anchor(item) for item in medium_overlap_items),
        "relative_relation": any(_RELATIVE_PATTERN.search(item.content) for item in medium_overlap_items) or any(
            item.time_stamp for item in medium_overlap_items
        ),
        "bridge_fact": (
            len(medium_overlap_items) >= 2
            and (
                len(bridge_sessions) >= 2
                or len(bridge_sources) >= 2
                or len(bridge_speakers) >= 2
            )
        ),
        "target_fact": _has_relevant_support(question_tokens, selected_items, threshold=0.14),
        "side_a_support": side_a_ok,
        "side_b_support": side_b_ok,
        "shared_support": len(medium_overlap_items) >= 2,
    }


def _redundancy_ratio(items: List[EvidenceItem]) -> float:
    if len(items) < 2:
        return 0.0
    token_sets = [_content_tokens(item.content) for item in items]
    scores: List[float] = []
    for index, token_set in enumerate(token_sets):
        for other_index in range(index + 1, len(token_sets)):
            score = _jaccard(token_set, token_sets[other_index])
            if score > 0:
                scores.append(score)
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def _top_run_monoculture_len(selected_rows: List[Dict[str, Any]]) -> int:
    if not selected_rows:
        return 0
    top_rows = sorted(
        (dict(row) for row in selected_rows),
        key=lambda row: int(row.get("selected_rank") or 10 ** 9),
    )[:8]
    max_run = 1
    for field in ("source", "session_id", "speaker_name"):
        current_run = 1
        current_max = 1
        for prev, cur in zip(top_rows, top_rows[1:]):
            prev_value = prev.get(field)
            cur_value = cur.get(field)
            if prev_value and cur_value and prev_value == cur_value:
                current_run += 1
                current_max = max(current_max, current_run)
            else:
                current_run = 1
        max_run = max(max_run, current_max)
    return max_run if top_rows else 0


def _slot_family(slot_name: str) -> str:
    return _SLOT_FAMILY_BY_SLOT.get(slot_name, slot_name)


def _slot_weighted_gap(question_type_hint: str, missing_slot_families: List[str], required_slot_families: List[str]) -> float:
    slot_weights = QUESTION_TYPE_TO_SLOT_WEIGHTS.get(
        question_type_hint,
        QUESTION_TYPE_TO_SLOT_WEIGHTS["direct"],
    )
    denom = sum(slot_weights.get(family, 0.5) for family in required_slot_families) or 1.0
    numer = sum(slot_weights.get(family, 0.5) for family in missing_slot_families)
    return min(1.0, numer / denom)


def _candidate_can_fill_slot(
    *,
    slot_name: str,
    row: Dict[str, Any],
    question_tokens: set[str],
    selected_source_dist: Dict[str, int],
    selected_session_dist: Dict[str, int],
    question_entities: List[str],
) -> bool:
    overlap = _row_overlap(question_tokens, row)
    preview = _row_preview(row)
    row_speaker = str(row.get("speaker_name") or "")
    row_entities = [str(entity) for entity in row.get("entity_list", []) if isinstance(entity, str)]
    source = str(row.get("source") or "")
    session_id = str(row.get("session_id") or "")

    if slot_name in {"direct_support", "target_event", "target_fact"}:
        return overlap >= 0.14
    if slot_name == "target_value_anchor":
        return overlap >= 0.10 and _row_has_value_anchor(row)
    if slot_name == "time_anchor":
        return overlap >= 0.10 and _row_has_time_anchor(row)
    if slot_name == "relative_relation":
        return overlap >= 0.08 and _row_has_relative_relation(row)
    if slot_name == "bridge_fact":
        return overlap >= 0.10 and (
            (source and source not in selected_source_dist)
            or (session_id and session_id not in selected_session_dist)
        )
    if slot_name in {"side_a_support", "side_b_support"}:
        if overlap < 0.08:
            return False
        return any(
            entity in preview or entity == row_speaker or entity in row_entities
            for entity in question_entities
        ) or bool(row_speaker)
    if slot_name == "shared_support":
        return overlap >= 0.08 and bool(row_entities or row_speaker)
    return False


def _fillable_slots_in_candidate_pool(
    *,
    missing_slots: List[str],
    candidate_rows: List[Dict[str, Any]],
    question_tokens: set[str],
    selected_source_dist: Dict[str, int],
    selected_session_dist: Dict[str, int],
    question_entities: List[str],
) -> List[str]:
    fillable: List[str] = []
    for slot_name in missing_slots:
        for row in candidate_rows:
            if row.get("selected_rank") is not None:
                continue
            if _candidate_can_fill_slot(
                slot_name=slot_name,
                row=row,
                question_tokens=question_tokens,
                selected_source_dist=selected_source_dist,
                selected_session_dist=selected_session_dist,
                question_entities=question_entities,
            ):
                fillable.append(slot_name)
                break
    return fillable


def _swappable_tail_count(
    selected_rows: List[Dict[str, Any]],
    *,
    dominant_source: Optional[str],
    dominant_session: Optional[str],
    redundancy_ratio: float,
) -> int:
    if not selected_rows:
        return 0
    tail_rows = sorted(
        (dict(row) for row in selected_rows),
        key=lambda row: int(row.get("selected_rank") or 10 ** 9),
    )[-6:]
    count = 0
    for row in tail_rows:
        row_source = row.get("source")
        row_session = row.get("session_id")
        if dominant_source and row_source == dominant_source:
            count += 1
            continue
        if dominant_session and row_session == dominant_session:
            count += 1
            continue
        if redundancy_ratio >= 0.35:
            count += 1
    return count


def _repairability_score(
    *,
    swappable_tail_count: int,
    has_alt_source_candidate: bool,
    has_alt_session_candidate: bool,
    fillable_slots_in_candidate_pool: List[str],
    selected_token_count: int,
) -> float:
    score = 0.0
    if swappable_tail_count >= 1:
        score += 0.30
    if has_alt_source_candidate:
        score += 0.20
    if has_alt_session_candidate:
        score += 0.20
    if fillable_slots_in_candidate_pool:
        score += 0.20
    if selected_token_count <= 760:
        score += 0.10
    return min(1.0, score)


def validate_pack(question: str, compiled_pack: CompiledEvidencePack) -> Dict[str, Any]:
    selected_items = list(compiled_pack.evidence_items)
    selected_source_dist = _count_dist(item.source for item in selected_items)
    selected_session_dist = _count_dist(item.session_id for item in selected_items)
    selected_speaker_dist = _count_speaker_dist(selected_items)

    candidate_rows = list(compiled_pack.candidate_rows)
    candidate_source_dist = _count_candidate_field(candidate_rows, "source")
    candidate_session_dist = _count_candidate_field(candidate_rows, "session_id")
    candidate_speaker_dist = _count_candidate_speakers(candidate_rows)

    question_type_hint = compiled_pack.question_type_hint
    schema = get_question_schema(question, question_type_hint=question_type_hint)
    question_tokens = _content_tokens(question)
    question_entities = _extract_question_entities(question)
    required_slots = resolve_required_slots(question, question_type_hint=question_type_hint)
    required_slot_families = resolve_required_slot_families(
        question,
        question_type_hint=question_type_hint,
    )
    slot_signals = _build_slot_signals(
        question=question,
        question_type_hint=question_type_hint,
        question_tokens=question_tokens,
        question_entities=question_entities,
        selected_items=selected_items,
        selected_rows=list(compiled_pack.selected_rows),
        candidate_rows=candidate_rows,
        selected_source_dist=selected_source_dist,
        selected_session_dist=selected_session_dist,
    )
    slot_status = {
        family: bool(signal.get("selected_hit", False))
        for family, signal in slot_signals.items()
        if bool(signal.get("required", False))
    }
    missing_slot_families = [
        family
        for family in required_slot_families
        if not slot_signals.get(family, {}).get("selected_hit", False)
    ]
    missing_slots = list(missing_slot_families)

    issues: List[str] = []
    selected_count = len(selected_items)
    source_dom_share = _dominant_share(selected_source_dist)
    session_dom_share = _dominant_share(selected_session_dist)
    speaker_dom_share = _dominant_share(selected_speaker_dist)
    redundancy_ratio = _redundancy_ratio(selected_items)
    source_monoculture = (
        selected_count >= 4
        and source_dom_share >= 0.85
        and len(candidate_source_dist) > len(selected_source_dist)
    )
    session_monoculture = (
        selected_count >= 4
        and session_dom_share >= 0.85
        and len(candidate_session_dist) > len(selected_session_dist)
    )
    speaker_monoculture = (
        question_type_hint in {"commonality", "relation-hop"}
        and selected_count >= 4
        and speaker_dom_share >= 0.85
        and len(candidate_speaker_dist) > len(selected_speaker_dist)
    )
    high_redundancy = redundancy_ratio >= 0.35
    low_session_spread = (
        question_type_hint in {"commonality", "relation-hop"}
        and len(selected_session_dist) < 2
        and len(candidate_session_dist) >= 2
    )

    if source_monoculture:
        issues.append("source_monoculture")
    if session_monoculture:
        issues.append("session_monoculture")
    if speaker_monoculture:
        issues.append("speaker_monoculture")
    if high_redundancy:
        issues.append("high_redundancy")
    if low_session_spread:
        issues.append("low_session_spread")

    selected_rows = list(compiled_pack.selected_rows)
    dominant_source = max(selected_source_dist, key=selected_source_dist.get) if selected_source_dist else None
    dominant_session = max(selected_session_dist, key=selected_session_dist.get) if selected_session_dist else None
    fillable_slots_in_candidate_pool = [
        family
        for family in missing_slot_families
        if slot_signals.get(family, {}).get("candidate_hit", False)
    ]
    missing_slots_unfillable = [
        family for family in missing_slot_families if family not in fillable_slots_in_candidate_pool
    ]
    has_alt_source_candidate = any(
        source_name not in selected_source_dist
        for source_name in candidate_source_dist
    )
    has_alt_session_candidate = any(
        session_name not in selected_session_dist
        for session_name in candidate_session_dist
    )
    top_run_monoculture_len = _top_run_monoculture_len(selected_rows)
    selected_token_count = int(compiled_pack.truncation_meta.get("selected_token_count", 0))
    swappable_tail_count = _swappable_tail_count(
        selected_rows,
        dominant_source=dominant_source,
        dominant_session=dominant_session,
        redundancy_ratio=redundancy_ratio,
    )
    repairability_score = _repairability_score(
        swappable_tail_count=swappable_tail_count,
        has_alt_source_candidate=has_alt_source_candidate,
        has_alt_session_candidate=has_alt_session_candidate,
        fillable_slots_in_candidate_pool=fillable_slots_in_candidate_pool,
        selected_token_count=selected_token_count,
    )
    slot_weighted_gap = _slot_weighted_gap(
        question_type_hint,
        missing_slot_families,
        required_slot_families,
    )

    need_support = bool(missing_slot_families)
    need_repack_hint = bool(issues)

    return {
        "question_type_hint": question_type_hint,
        "schema_description": schema.description,
        "required_slots": required_slots,
        "required_slot_families": required_slot_families,
        "slot_status": slot_status,
        "slot_signals": slot_signals,
        "missing_slots": missing_slots,
        "missing_slot_families": missing_slot_families,
        "fillable_slots_in_candidate_pool": fillable_slots_in_candidate_pool,
        "missing_slots_unfillable": missing_slots_unfillable,
        "slot_weighted_gap": slot_weighted_gap,
        "issues": issues,
        "need_support": need_support,
        "need_repack_hint": need_repack_hint,
        "selected_count": selected_count,
        "selected_token_count": selected_token_count,
        "selected_source_dist": selected_source_dist,
        "selected_session_dist": selected_session_dist,
        "selected_speaker_dist": selected_speaker_dist,
        "candidate_source_dist": candidate_source_dist,
        "candidate_session_dist": candidate_session_dist,
        "candidate_speaker_dist": candidate_speaker_dist,
        "source_monoculture": source_monoculture,
        "session_monoculture": session_monoculture,
        "speaker_monoculture": speaker_monoculture,
        "high_redundancy": high_redundancy,
        "low_session_spread": low_session_spread,
        "dominant_source_share": source_dom_share,
        "dominant_session_share": session_dom_share,
        "dominant_speaker_share": speaker_dom_share,
        "selected_source_entropy": _entropy(selected_source_dist),
        "selected_session_entropy": _entropy(selected_session_dist),
        "selected_speaker_entropy": _entropy(selected_speaker_dist),
        "top_run_monoculture_len": top_run_monoculture_len,
        "has_alt_source_candidate": has_alt_source_candidate,
        "has_alt_session_candidate": has_alt_session_candidate,
        "swappable_tail_count": swappable_tail_count,
        "repairability_score": repairability_score,
        "redundancy_ratio": redundancy_ratio,
    }
