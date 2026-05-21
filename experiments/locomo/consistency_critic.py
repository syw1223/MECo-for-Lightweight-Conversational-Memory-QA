from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Sequence

from compiler import CompiledEvidencePack
from evidence_schema import EvidenceItem


_TOKEN_PATTERN = re.compile(r"\b\w+\b")
_EXACT_VALUE_QUESTION_PATTERN = re.compile(
    r"\b(who|where|which|how many|what kind|what type|what name|what city|what town|what date|what time)\b",
    re.IGNORECASE,
)
_TEMPORAL_QUESTION_PATTERN = re.compile(
    r"\b(when|before|after|earlier|later|first|last|during)\b",
    re.IGNORECASE,
)
_GENERIC_ANSWER_PATTERN = re.compile(
    r"\b(someone|somewhere|something|none|unknown|unclear|not mentioned|no evidence|home country)\b",
    re.IGNORECASE,
)
_DATE_PATTERN = re.compile(
    r"\b(?:\d{4}|\d{1,2}[-/]\d{1,2}(?:[-/]\d{2,4})?|"
    r"january|february|march|april|may|june|july|august|september|october|november|december|"
    r"spring|summer|fall|autumn|winter)\b",
    re.IGNORECASE,
)
_VALUE_PATTERN = re.compile(
    r"\b\d+\b|\"[^\"]+\"|'[^']+'|\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b"
)


@dataclass
class CritiqueResult:
    need_repair: bool
    critique_labels: List[str] = field(default_factory=list)
    error_family: str = "none"
    question_family: str = "open_other"
    primary_slot_type: str = "generic"
    preferred_sources: List[str] = field(default_factory=list)
    target_slots: List[str] = field(default_factory=list)
    repair_focus: List[str] = field(default_factory=list)
    source_consistency: Dict[str, str] = field(default_factory=dict)
    source_conflict: Dict[str, bool] = field(default_factory=dict)
    confidence: float = 0.0
    rationale: str = ""
    source_cues: Dict[str, List[str]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "need_repair": self.need_repair,
            "critique_labels": list(self.critique_labels),
            "error_family": self.error_family,
            "question_family": self.question_family,
            "primary_slot_type": self.primary_slot_type,
            "preferred_sources": list(self.preferred_sources),
            "target_slots": list(self.target_slots),
            "repair_focus": list(self.repair_focus),
            "source_consistency": dict(self.source_consistency),
            "source_conflict": dict(self.source_conflict),
            "confidence": float(self.confidence),
            "rationale": self.rationale,
            "source_cues": {key: list(value) for key, value in self.source_cues.items()},
        }


def _tokenize(text: str) -> List[str]:
    return [token.lower() for token in _TOKEN_PATTERN.findall(text)]


def _content_tokens(text: str) -> set[str]:
    return {token for token in _tokenize(text) if len(token) > 1}


def _question_overlap(question_tokens: set[str], item: EvidenceItem) -> float:
    content_tokens = _content_tokens(item.content)
    if not question_tokens or not content_tokens:
        return 0.0
    return len(question_tokens & content_tokens) / max(1, len(question_tokens))


def _is_value_bearing(text: str) -> bool:
    return bool(_VALUE_PATTERN.search(text))


def _has_time_anchor(text: str, item: EvidenceItem) -> bool:
    return bool(item.time_stamp) or bool(_DATE_PATTERN.search(text))


def _is_temporal_question(question: str) -> bool:
    return bool(_TEMPORAL_QUESTION_PATTERN.search(question))


def _is_exact_value_question(question: str) -> bool:
    return bool(_EXACT_VALUE_QUESTION_PATTERN.search(question))


def _looks_abstain(answer: str) -> bool:
    lowered = answer.strip().lower()
    return (
        not lowered
        or "no evidence" in lowered
        or "not mentioned" in lowered
        or "no specific" in lowered
        or lowered.startswith("no ")
    )


def _looks_list_question(question: str) -> bool:
    lowered = question.lower()
    return any(
        phrase in lowered
        for phrase in (
            "which ",
            "what items",
            "which items",
            "which cities",
            "which geographical locations",
            "which endorsement deals",
            "what sports",
            "what movies",
            "what books",
            "what locations",
            "what fields",
            "what are",
        )
    )


def _estimate_answer_item_count(answer: str) -> int:
    compact = answer.strip()
    if not compact:
        return 0
    parts = [
        segment.strip()
        for segment in re.split(r",| and | or |/|\n", compact)
        if segment.strip()
    ]
    return max(1, len(parts))


def _primary_slot_type(question: str) -> str:
    lowered = question.lower()
    if "how many" in lowered or "how long ago" in lowered:
        return "count"
    if any(phrase in lowered for phrase in ("who", "whose")):
        return "person"
    if any(phrase in lowered for phrase in ("where", "where did", "where does")):
        return "location"
    if _looks_list_question(question):
        return "list"
    if any(
        phrase in lowered
        for phrase in (
            "what kind",
            "what type",
            "what city",
            "what town",
            "what name",
            "what book",
            "what symbols",
            "which",
            "what did",
            "what do",
            "what does",
        )
    ):
        return "attribute"
    if any(phrase in lowered for phrase in ("when", "what date", "what time", "what year", "what month", "what day")):
        return "time"
    return "generic"


def _question_family(question: str, primary_slot_type: str) -> str:
    lowered = question.lower().strip()
    if primary_slot_type != "generic":
        return "fact_slot"
    if (
        lowered.startswith(("would ", "is ", "are ", "does ", "do ", "did ", "could ", "should ", "can "))
        or " likely " in f" {lowered} "
        or "be considered" in lowered
        or "is there evidence" in lowered
    ):
        return "yes_no_inference"
    return "open_other"


def _build_source_cues(
    question_tokens: set[str],
    candidate_pool: Sequence[EvidenceItem],
) -> Dict[str, List[str]]:
    grouped: Dict[str, List[tuple[float, str]]] = {}
    for item in candidate_pool:
        score = float(item.fused_score if item.fused_score else item.score)
        score += 0.5 * _question_overlap(question_tokens, item)
        grouped.setdefault(item.source or "unknown", []).append((score, item.content.strip()))

    source_cues: Dict[str, List[str]] = {}
    for source, rows in grouped.items():
        rows.sort(reverse=True)
        source_cues[source] = [content[:180] for _, content in rows[:2]]
    return source_cues


def run_consistency_critic(
    *,
    question: str,
    draft_answer: str,
    compiled_pack: CompiledEvidencePack,
    candidate_pool: Sequence[EvidenceItem],
) -> CritiqueResult:
    question_tokens = _content_tokens(question)
    primary_slot_type = _primary_slot_type(question)
    question_family = _question_family(question, primary_slot_type)
    selected_ids = {item.evidence_id for item in compiled_pack.evidence_items}
    unselected_items = [item for item in candidate_pool if item.evidence_id not in selected_ids]
    source_cues = _build_source_cues(question_tokens, candidate_pool)

    critique_labels: List[str] = []
    preferred_sources: List[str] = []
    target_slots: List[str] = []
    repair_focus: List[str] = []
    error_family = "none"
    confidence = 0.0

    selected_has_time = any(_has_time_anchor(item.content, item) for item in compiled_pack.evidence_items)
    unselected_has_s4_time = any(
        item.source == "S4_cold_store" and _has_time_anchor(item.content, item) and _question_overlap(question_tokens, item) >= 0.08
        for item in unselected_items
    )
    selected_has_value = any(
        _question_overlap(question_tokens, item) >= 0.08 and _is_value_bearing(item.content)
        for item in compiled_pack.evidence_items
    )
    candidate_value_count = sum(
        1
        for item in candidate_pool
        if _question_overlap(question_tokens, item) >= 0.08 and _is_value_bearing(item.content)
    )
    unselected_has_s4_value = any(
        item.source == "S4_cold_store" and _question_overlap(question_tokens, item) >= 0.08 and _is_value_bearing(item.content)
        for item in unselected_items
    )
    answer_is_abstain = _looks_abstain(draft_answer)
    answer_item_count = _estimate_answer_item_count(draft_answer)

    if answer_is_abstain and candidate_value_count > 0:
        error_family = "abstain"
        critique_labels.append("abstain")
        repair_focus.append(primary_slot_type if primary_slot_type != "generic" else "supported_value")
        confidence = max(confidence, 0.85)

    if _looks_list_question(question) and candidate_value_count >= 2 and answer_item_count <= 1 and not answer_is_abstain:
        error_family = "partial_list"
        critique_labels.append("partial_list")
        repair_focus.append("list_completion")
        confidence = max(confidence, 0.75)

    if _is_exact_value_question(question):
        answer_generic = not draft_answer or bool(_GENERIC_ANSWER_PATTERN.search(draft_answer))
        answer_looks_value_like = _is_value_bearing(draft_answer)
        if (answer_generic or not answer_looks_value_like or not selected_has_value) and unselected_has_s4_value:
            if error_family == "none":
                error_family = "exact_value"
            critique_labels.extend(["missing_exact_value", "underused_S4"])
            preferred_sources.append("S4_cold_store")
            target_slots.append("exact_value")
            repair_focus.append(primary_slot_type if primary_slot_type != "generic" else "exact_value")
            confidence = max(confidence, 0.8)

    if _is_temporal_question(question):
        answer_has_time = bool(_DATE_PATTERN.search(draft_answer))
        if (not answer_has_time or not selected_has_time) and unselected_has_s4_time:
            if error_family == "none":
                error_family = "temporal_binding"
            critique_labels.append("weak_temporal_binding")
            if "S4_cold_store" not in preferred_sources:
                preferred_sources.append("S4_cold_store")
            if "time_anchor" not in target_slots:
                target_slots.append("time_anchor")
            repair_focus.append("time_anchor")
            confidence = max(confidence, 0.7)

    s4_value = any(
        item.source == "S4_cold_store" and _is_value_bearing(item.content) and _question_overlap(question_tokens, item) >= 0.10
        for item in candidate_pool
    )
    s2_value = any(
        item.source == "S2_lightmem" and _is_value_bearing(item.content) and _question_overlap(question_tokens, item) >= 0.10
        for item in candidate_pool
    )
    value_conflict = s4_value and s2_value and bool(_GENERIC_ANSWER_PATTERN.search(draft_answer))
    if value_conflict:
        critique_labels.append("cross_source_value_conflict")

    if not critique_labels:
        critique_labels.append("no_repair_needed")
        error_family = "none"

    source_consistency = {
        "entity": "strong" if selected_has_value else "weak",
        "time": "strong" if selected_has_time else "weak",
        "source_balance": "weak" if preferred_sources else "strong",
    }
    source_conflict = {
        "value_conflict": value_conflict,
        "time_conflict": False,
    }

    critique_labels = list(dict.fromkeys(critique_labels))
    preferred_sources = list(dict.fromkeys(preferred_sources))
    target_slots = list(dict.fromkeys(target_slots))
    repair_focus = list(dict.fromkeys(repair_focus))
    need_repair = any(label != "no_repair_needed" for label in critique_labels)
    rationale = ", ".join(critique_labels)

    return CritiqueResult(
        need_repair=need_repair,
        critique_labels=critique_labels,
        error_family=error_family,
        question_family=question_family,
        primary_slot_type=primary_slot_type,
        preferred_sources=preferred_sources,
        target_slots=target_slots,
        repair_focus=repair_focus,
        source_consistency=source_consistency,
        source_conflict=source_conflict,
        confidence=confidence,
        rationale=rationale,
        source_cues=source_cues,
    )
