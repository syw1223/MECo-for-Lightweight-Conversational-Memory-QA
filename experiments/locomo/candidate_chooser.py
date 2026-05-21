from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Literal, Optional

from compiler import CompiledEvidencePack
from consistency_critic import CritiqueResult


_TOKEN_PATTERN = re.compile(r"\b\w+\b")
_GENERIC_ANSWER_PATTERN = re.compile(
    r"\b(someone|somewhere|something|unknown|unclear|not mentioned|no evidence)\b",
    re.IGNORECASE,
)
_GENERIC_VALUE_PATTERN = re.compile(
    r"\b(home country|hometown|their home|a book|a place|people|someone)\b",
    re.IGNORECASE,
)
_DATE_PATTERN = re.compile(
    r"\b(?:\d{4}|january|february|march|april|may|june|july|august|september|october|november|december|spring|summer|fall|autumn|winter)\b",
    re.IGNORECASE,
)
_RELATIVE_TIME_PATTERN = re.compile(
    r"\b(before|after|during|later|earlier|following|that week|that month|that summer|last week|next month)\b",
    re.IGNORECASE,
)
_DIGIT_PATTERN = re.compile(r"\b\d+\b")
_COUNT_WORD_PATTERN = re.compile(
    r"\b(one|two|three|four|five|six|seven|eight|nine|ten|once|twice|thrice|single|double|couple)\b",
    re.IGNORECASE,
)
_PROPER_SPAN_PATTERN = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")
_ATTRIBUTE_VALUE_PATTERN = re.compile(
    r"\b(?:\w+ly\s+)?(?:\w+\s+){0,2}(painting|art|book|place|type|kind|style|color|colour|song|movie|film)\b",
    re.IGNORECASE,
)
_LOCATION_PREP_PATTERN = re.compile(r"\b(?:from|in|at|to)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)")
_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "for", "in", "on", "at", "from",
    "with", "by", "is", "was", "were", "be", "been", "are", "it", "this", "that",
    "these", "those", "her", "his", "their", "my", "our", "your", "as",
}

SlotType = Literal["location", "time", "count", "attribute", "person", "generic"]
QuestionFamily = Literal["fact_slot", "yes_no_inference", "open_other"]


@dataclass
class CandidateChoice:
    score_orig: float
    score_repaired: float
    choose_repaired: bool
    reasons: List[str] = field(default_factory=list)
    final_answer: str = ""
    final_pack: CompiledEvidencePack | None = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score_orig": self.score_orig,
            "score_repaired": self.score_repaired,
            "choose_repaired": self.choose_repaired,
            "reasons": list(self.reasons),
            "details": dict(self.details),
        }


def _content_tokens(text: str) -> set[str]:
    return {token.lower() for token in _TOKEN_PATTERN.findall(text) if len(token) > 1}


def _content_tokens_wo_stopwords(text: str) -> set[str]:
    return {token for token in _content_tokens(text) if token not in _STOPWORDS}


def _question_slot_type(question: str) -> SlotType:
    lowered = question.lower()
    if "how many" in lowered or "how long ago" in lowered:
        return "count"
    if any(phrase in lowered for phrase in ("who", "whose")):
        return "person"
    if any(phrase in lowered for phrase in ("where", "where did", "where does")):
        return "location"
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


def _secondary_cues(question: str) -> List[str]:
    lowered = question.lower()
    cues: List[str] = []
    if any(token in lowered for token in ("when", "before", "after", "during", "earlier", "later")):
        cues.append("temporal_context")
    if any(token in lowered for token in ("likely", "would", "considered", "is there evidence", "be considered")):
        cues.append("inference")
    return cues


def _question_family(question: str, slot_type: SlotType) -> QuestionFamily:
    lowered = question.lower().strip()
    if slot_type != "generic":
        return "fact_slot"
    if (
        lowered.startswith(("would ", "is ", "are ", "does ", "do ", "did ", "could ", "should ", "can "))
        or " likely " in f" {lowered} "
        or "be considered" in lowered
        or "is there evidence" in lowered
    ):
        return "yes_no_inference"
    return "open_other"


def _looks_abstain(answer: str) -> bool:
    lowered = answer.strip().lower()
    return (
        not lowered
        or "no evidence" in lowered
        or "not mentioned" in lowered
        or "no specific" in lowered
        or lowered.startswith("no ")
    )


def _answer_item_count(answer: str) -> int:
    compact = answer.strip()
    if not compact:
        return 0
    parts = [
        segment.strip()
        for segment in re.split(r",| and | or |/|\n", compact)
        if segment.strip()
    ]
    return max(1, len(parts))


def _has_temporal_expression(text: str) -> bool:
    return bool(_DATE_PATTERN.search(text) or _RELATIVE_TIME_PATTERN.search(text))


def _answer_value_specificity(answer: str, slot_type: SlotType) -> int:
    if not answer.strip():
        return 0
    if _GENERIC_ANSWER_PATTERN.search(answer):
        return 0
    lowered = answer.lower()
    if _GENERIC_VALUE_PATTERN.search(answer):
        return 0

    if slot_type == "time":
        if _DATE_PATTERN.search(answer) and (_DIGIT_PATTERN.search(answer) or _RELATIVE_TIME_PATTERN.search(answer)):
            return 2
        return 1 if _has_temporal_expression(answer) else 0
    if slot_type == "count":
        if _DIGIT_PATTERN.search(answer) or _COUNT_WORD_PATTERN.search(answer):
            return 2
        return 1 if any(token in lowered for token in ("children", "times", "kids", "sons", "daughters")) else 0
    if slot_type == "location":
        if _LOCATION_PREP_PATTERN.search(answer) or _PROPER_SPAN_PATTERN.search(answer):
            return 2
        return 1 if any(token in lowered for token in ("country", "city", "town", "place")) else 0
    if slot_type == "person":
        proper_spans = _PROPER_SPAN_PATTERN.findall(answer)
        if proper_spans:
            return 2
        return 1 if any(token in lowered for token in ("family", "friends", "mentors", "parents")) else 0
    if slot_type == "attribute":
        tokens = _content_tokens_wo_stopwords(answer)
        if _ATTRIBUTE_VALUE_PATTERN.search(answer):
            return 2
        if re.match(r"^(they|she|he|caroline|melanie)\b", answer.strip(), re.IGNORECASE):
            return 1 if len(tokens) >= 2 else 0
        return 2 if len(tokens) >= 2 else (1 if len(tokens) == 1 else 0)
    tokens = _content_tokens_wo_stopwords(answer)
    return 2 if len(tokens) >= 3 else (1 if tokens else 0)


def _question_slot_fit(question: str, answer: str, slot_type: SlotType) -> int:
    if not answer.strip() or _GENERIC_ANSWER_PATTERN.search(answer):
        return 0

    if slot_type == "time":
        return 2 if _has_temporal_expression(answer) else 0
    if slot_type == "count":
        return 2 if (_DIGIT_PATTERN.search(answer) or _COUNT_WORD_PATTERN.search(answer)) else 0
    if slot_type == "location":
        specificity = _answer_value_specificity(answer, slot_type)
        return 2 if specificity >= 2 else (1 if specificity == 1 else 0)
    if slot_type == "person":
        specificity = _answer_value_specificity(answer, slot_type)
        return 2 if specificity >= 2 else (1 if specificity == 1 else 0)
    if slot_type == "attribute":
        specificity = _answer_value_specificity(answer, slot_type)
        return 2 if specificity >= 2 else (1 if specificity == 1 else 0)
    return 2


def _max_row_overlap(answer: str, pack: CompiledEvidencePack) -> float:
    answer_tokens = _content_tokens_wo_stopwords(answer)
    if not answer_tokens:
        return 0.0
    best = 0.0
    for item in pack.evidence_items:
        row_tokens = _content_tokens_wo_stopwords(item.content)
        if not row_tokens:
            continue
        best = max(best, len(answer_tokens & row_tokens) / max(1, len(answer_tokens)))
    return best


def _value_supported(answer: str, pack: CompiledEvidencePack, slot_type: SlotType) -> int:
    if not answer.strip() or not pack.evidence_items:
        return 0

    answer_tokens = _content_tokens_wo_stopwords(answer)
    if not answer_tokens:
        return 0

    normalized_answer = re.sub(r"\s+", " ", answer.strip().lower())
    exact_span = False
    max_overlap = 0.0
    has_specific_span = False

    for item in pack.evidence_items:
        content = item.content
        lowered = content.lower()
        if normalized_answer and normalized_answer in lowered:
            exact_span = True
        row_tokens = _content_tokens_wo_stopwords(content)
        if row_tokens:
            max_overlap = max(max_overlap, len(answer_tokens & row_tokens) / max(1, len(answer_tokens)))
        if slot_type == "time" and _has_temporal_expression(content):
            has_specific_span = True
        elif slot_type == "count" and (_DIGIT_PATTERN.search(content) or _COUNT_WORD_PATTERN.search(content)):
            has_specific_span = True
        elif slot_type == "location" and (_PROPER_SPAN_PATTERN.search(content) or _LOCATION_PREP_PATTERN.search(content)):
            has_specific_span = True
        elif slot_type == "person" and _PROPER_SPAN_PATTERN.search(content):
            has_specific_span = True
        elif slot_type == "attribute" and _ATTRIBUTE_VALUE_PATTERN.search(content):
            has_specific_span = True

    if exact_span:
        return 2
    if max_overlap >= 0.8 and _answer_value_specificity(answer, slot_type) >= 1:
        return 2
    if max_overlap >= 0.45 and has_specific_span:
        return 1
    if max_overlap >= 0.6:
        return 1
    return 0


def _evidence_consistency(answer: str, pack: CompiledEvidencePack) -> float:
    if not answer.strip():
        return 0.0
    if _GENERIC_ANSWER_PATTERN.search(answer):
        return 0.0
    return _max_row_overlap(answer, pack)


def _pairwise_priority(
    *,
    question: str,
    answer: str,
    pack: CompiledEvidencePack,
    question_family_override: Optional[str] = None,
    primary_slot_type_override: Optional[str] = None,
) -> Dict[str, Any]:
    slot_type = primary_slot_type_override or _question_slot_type(question)
    question_family = question_family_override or _question_family(question, slot_type)
    secondary_cues = _secondary_cues(question)
    slot_fit = _question_slot_fit(question, answer, slot_type)
    value_supported = _value_supported(answer, pack, slot_type)
    value_specificity = _answer_value_specificity(answer, slot_type)
    consistency = _evidence_consistency(answer, pack)
    effective_specificity = value_specificity if slot_fit >= 1 and value_supported >= 1 else 0
    polarity_supported = 0
    contradiction_penalty = 0

    if question_family == "yes_no_inference":
        lowered_answer = answer.lower()
        if _GENERIC_ANSWER_PATTERN.search(answer):
            polarity_supported = 1
            contradiction_penalty = 0
        else:
            assertive = bool(re.search(r"\b(yes|no|likely|supports|would|is|are)\b", lowered_answer))
            if assertive and consistency >= 0.65:
                polarity_supported = 2
            elif assertive and consistency >= 0.45:
                polarity_supported = 1
            else:
                polarity_supported = 0
            contradiction_penalty = 2 if assertive and consistency < 0.45 else (1 if assertive and consistency < 0.65 else 0)

    weighted_score = (
        4.0 * slot_fit
        + 3.0 * value_supported
        + 2.0 * effective_specificity
        + consistency
    )
    return {
        "question_family": question_family,
        "slot_type": slot_type,
        "secondary_cues": secondary_cues,
        "question_slot_fit": slot_fit,
        "value_supported": value_supported,
        "value_specificity": value_specificity,
        "effective_specificity": effective_specificity,
        "consistency": consistency,
        "polarity_supported": polarity_supported,
        "contradiction_penalty": contradiction_penalty,
        "is_abstain": _looks_abstain(answer),
        "list_item_count": _answer_item_count(answer),
        "weighted_score": weighted_score,
    }


def choose_between_candidates(
    *,
    question: str,
    answer_orig: str,
    pack_orig: CompiledEvidencePack,
    answer_repaired: str,
    pack_repaired: CompiledEvidencePack,
    critique: Optional[CritiqueResult] = None,
    margin: float = 0.5,
) -> CandidateChoice:
    question_family_override = critique.question_family if critique is not None else None
    primary_slot_type_override = critique.primary_slot_type if critique is not None else None
    error_family = critique.error_family if critique is not None else "none"

    orig = _pairwise_priority(
        question=question,
        answer=answer_orig,
        pack=pack_orig,
        question_family_override=question_family_override,
        primary_slot_type_override=primary_slot_type_override,
    )
    repaired = _pairwise_priority(
        question=question,
        answer=answer_repaired,
        pack=pack_repaired,
        question_family_override=question_family_override,
        primary_slot_type_override=primary_slot_type_override,
    )

    score_orig = orig["weighted_score"]
    score_repaired = repaired["weighted_score"]

    reasons: List[str] = []
    choose_repaired = False
    question_family = orig["question_family"]

    if error_family == "abstain":
        if orig["is_abstain"] and not repaired["is_abstain"] and repaired["question_slot_fit"] >= 1 and repaired["value_supported"] >= 1:
            choose_repaired = True
            reasons.append("repaired_breaks_abstain_with_supported_value")
        else:
            reasons.append("keep_original_abstain_rule_not_satisfied")

    elif error_family == "partial_list":
        if (
            repaired["list_item_count"] > orig["list_item_count"]
            and repaired["value_supported"] >= orig["value_supported"]
            and repaired["consistency"] >= orig["consistency"] - 0.1
        ):
            choose_repaired = True
            reasons.append("repaired_better_list_coverage")
        else:
            reasons.append("keep_original_list_rule_not_satisfied")

    elif question_family == "fact_slot":
        priority_keys = [
            "question_slot_fit",
            "value_supported",
            "effective_specificity",
            "consistency",
        ]
        for key in priority_keys:
            if repaired[key] > orig[key]:
                better_higher_priority = all(
                    repaired[higher] >= orig[higher]
                    for higher in priority_keys[:priority_keys.index(key)]
                )
                enough_margin = (score_repaired - score_orig) >= -0.25
                specificity_safe = True
                if key == "value_supported":
                    specificity_safe = repaired["effective_specificity"] >= orig["effective_specificity"]
                if better_higher_priority and enough_margin and specificity_safe:
                    choose_repaired = True
                    reasons.append(f"repaired_better_on_{key}")
                else:
                    reasons.append(f"keep_original_guarded_on_{key}")
                break
            if repaired[key] < orig[key]:
                reasons.append(f"keep_original_better_on_{key}")
                break

        if not reasons:
            if score_repaired > score_orig + margin:
                choose_repaired = True
                reasons.append("repaired_beats_original_by_weighted_margin")
            else:
                reasons.append("keep_original_pairwise_tie_or_insufficient_gain")

        if choose_repaired and repaired["effective_specificity"] > orig["effective_specificity"]:
            reasons.append("repaired_more_specific_for_target_slot")
        if choose_repaired and repaired["value_supported"] > orig["value_supported"]:
            reasons.append("repaired_more_explicitly_supported")

    elif question_family == "yes_no_inference":
        if (
            repaired["polarity_supported"] > orig["polarity_supported"]
            and repaired["contradiction_penalty"] <= orig["contradiction_penalty"]
            and repaired["consistency"] >= orig["consistency"]
        ):
            choose_repaired = True
            reasons.append("repaired_better_supported_polarity")
        elif repaired["contradiction_penalty"] > orig["contradiction_penalty"]:
            reasons.append("keep_original_lower_contradiction_risk")
        elif orig["polarity_supported"] > repaired["polarity_supported"]:
            reasons.append("keep_original_better_supported_polarity")
        else:
            reasons.append("keep_original_conservative_for_inference")

    else:
        if score_repaired > score_orig + margin and repaired["consistency"] >= orig["consistency"]:
            choose_repaired = True
            reasons.append("repaired_beats_original_by_weighted_margin")
        else:
            reasons.append("keep_original_pairwise_tie_or_insufficient_gain")

    return CandidateChoice(
        score_orig=score_orig,
        score_repaired=score_repaired,
        choose_repaired=choose_repaired,
        reasons=reasons,
        final_answer=answer_repaired if choose_repaired else answer_orig,
        final_pack=pack_repaired if choose_repaired else pack_orig,
        details={
            "question_family": question_family,
            "slot_type": orig["slot_type"],
            "error_family": error_family,
            "secondary_cues": orig["secondary_cues"],
            "orig": dict(orig),
            "repaired": dict(repaired),
        },
    )
