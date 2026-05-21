from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Optional


_QUESTION_TEMPORAL_PATTERN = re.compile(
    r"\b(when|before|after|earliest|latest|first|last|earlier|later|week|month|day|year|date|time)\b",
    re.IGNORECASE,
)
_QUESTION_COMMONALITY_PATTERN = re.compile(
    r"\b(in common|both|shared|similarly|same)\b",
    re.IGNORECASE,
)
_QUESTION_PREFERENCE_PATTERN = re.compile(
    r"\b(enjoy|prefer|likely|personality|habit|favorite|favourite)\b",
    re.IGNORECASE,
)
_QUESTION_RELATION_PATTERN = re.compile(
    r"\b(based on|why|how|because|suggest|infer|kind of|through|from .* to)\b",
    re.IGNORECASE,
)
_QUESTION_RELATIVE_TIME_PATTERN = re.compile(
    r"\b(before|after|ago|earlier|later|prior|following|since|during|week before|month before|day before|weekend|summer|winter|spring|autumn|fall)\b",
    re.IGNORECASE,
)
_QUESTION_EXACT_VALUE_PATTERN = re.compile(
    r"\b(who|whose|where|which|what city|what town|what date|what day|what month|what year|what time|what kind|what type|what was the name|how many|how long|what activities|what does|what did|what is|what are|what did .* (buy|cook|watch|recommend|research)|what .* called)\b",
    re.IGNORECASE,
)
_QUESTION_BRIDGE_PATTERN = re.compile(
    r"\b(based on|because|why|how did|how does|through|from .* to|lead to|caused|suggest|infer|due to|result of)\b",
    re.IGNORECASE,
)
_QUESTION_COUNTERPART_PATTERN = re.compile(
    r"\b(both|each|either|together|compare|similar|same|in common|shared|common|difference)\b",
    re.IGNORECASE,
)


SLOT_FAMILIES: List[str] = [
    "direct_support",
    "exact_value",
    "time_anchor",
    "relative_relation",
    "bridge",
    "counterpart",
    "shared_attribute",
]

QUESTION_TYPE_TO_SLOT_WEIGHTS: Dict[str, Dict[str, float]] = {
    "direct": {
        "direct_support": 1.0,
        "exact_value": 1.0,
        "time_anchor": 0.2,
        "relative_relation": 0.1,
        "bridge": 0.2,
        "counterpart": 0.2,
        "shared_attribute": 0.1,
    },
    "preference": {
        "direct_support": 1.0,
        "exact_value": 0.8,
        "time_anchor": 0.2,
        "relative_relation": 0.1,
        "bridge": 0.2,
        "counterpart": 0.3,
        "shared_attribute": 0.2,
    },
    "temporal": {
        "direct_support": 0.6,
        "exact_value": 0.5,
        "time_anchor": 1.0,
        "relative_relation": 1.0,
        "bridge": 0.4,
        "counterpart": 0.3,
        "shared_attribute": 0.2,
    },
    "relation-hop": {
        "direct_support": 0.6,
        "exact_value": 0.5,
        "time_anchor": 0.4,
        "relative_relation": 0.3,
        "bridge": 1.0,
        "counterpart": 0.4,
        "shared_attribute": 0.2,
    },
    "commonality": {
        "direct_support": 0.5,
        "exact_value": 0.4,
        "time_anchor": 0.3,
        "relative_relation": 0.2,
        "bridge": 0.3,
        "counterpart": 1.0,
        "shared_attribute": 1.0,
    },
}


@dataclass(frozen=True)
class QuestionSchema:
    question_type_hint: str
    required_slots: List[str]
    repair_slot_families: List[str]
    description: str


QUESTION_SCHEMAS: Dict[str, QuestionSchema] = {
    "direct": QuestionSchema(
        question_type_hint="direct",
        required_slots=["direct_support", "target_value_anchor"],
        repair_slot_families=["direct_support", "exact_value"],
        description="Single-hop factual lookup that should keep a direct supporting fact in the pack.",
    ),
    "temporal": QuestionSchema(
        question_type_hint="temporal",
        required_slots=["target_event", "time_anchor"],
        repair_slot_families=["direct_support", "time_anchor"],
        description="Time-sensitive lookup that should retain both the target event and its time anchor.",
    ),
    "relation-hop": QuestionSchema(
        question_type_hint="relation-hop",
        required_slots=["bridge_fact", "target_fact"],
        repair_slot_families=["bridge", "direct_support"],
        description="Multi-hop or inferential lookup that needs a bridge fact plus the final target fact.",
    ),
    "commonality": QuestionSchema(
        question_type_hint="commonality",
        required_slots=["side_a_support", "side_b_support", "shared_support"],
        repair_slot_families=["counterpart", "shared_attribute", "direct_support"],
        description="Comparison/commonality lookup that should surface support for both sides and the shared trait.",
    ),
    "preference": QuestionSchema(
        question_type_hint="preference",
        required_slots=["direct_support", "target_value_anchor"],
        repair_slot_families=["direct_support", "exact_value"],
        description="Preference/personality lookup that still behaves like direct support with answer-shaped anchors.",
    ),
}


def infer_question_type_hint(question: str) -> str:
    if _QUESTION_TEMPORAL_PATTERN.search(question):
        return "temporal"
    if _QUESTION_COMMONALITY_PATTERN.search(question):
        return "commonality"
    if _QUESTION_PREFERENCE_PATTERN.search(question):
        return "preference"
    if _QUESTION_RELATION_PATTERN.search(question):
        return "relation-hop"
    return "direct"


def requires_relative_time(question: str) -> bool:
    return bool(_QUESTION_RELATIVE_TIME_PATTERN.search(question))


def requires_exact_value(question: str) -> bool:
    return bool(_QUESTION_EXACT_VALUE_PATTERN.search(question))


def requires_bridge(question: str, *, question_type_hint: Optional[str] = None) -> bool:
    return bool(_QUESTION_BRIDGE_PATTERN.search(question)) or question_type_hint == "relation-hop"


def requires_counterpart(question: str, *, question_type_hint: Optional[str] = None) -> bool:
    return bool(_QUESTION_COUNTERPART_PATTERN.search(question)) or question_type_hint == "commonality"


def requires_shared_attribute(question: str, *, question_type_hint: Optional[str] = None) -> bool:
    return requires_counterpart(question, question_type_hint=question_type_hint)


def get_question_schema(
    question: Optional[str] = None,
    *,
    question_type_hint: Optional[str] = None,
) -> QuestionSchema:
    resolved_type = question_type_hint or infer_question_type_hint(question or "")
    return QUESTION_SCHEMAS.get(resolved_type, QUESTION_SCHEMAS["direct"])


def resolve_required_slots(
    question: str,
    *,
    question_type_hint: Optional[str] = None,
) -> List[str]:
    schema = get_question_schema(question, question_type_hint=question_type_hint)
    slots = list(schema.required_slots)
    if schema.question_type_hint == "temporal" and requires_relative_time(question):
        slots.append("relative_relation")
    return slots


def resolve_required_slot_families(
    question: str,
    *,
    question_type_hint: Optional[str] = None,
) -> List[str]:
    schema = get_question_schema(question, question_type_hint=question_type_hint)
    families = list(schema.repair_slot_families)

    if requires_exact_value(question) and "exact_value" not in families:
        families.append("exact_value")
    if schema.question_type_hint == "temporal" and re.search(r"\bwhen\b", question, re.IGNORECASE) and "exact_value" not in families:
        families.append("exact_value")
    if schema.question_type_hint == "temporal" and "time_anchor" not in families:
        families.append("time_anchor")
    if requires_relative_time(question) and "relative_relation" not in families:
        families.append("relative_relation")
    if requires_bridge(question, question_type_hint=schema.question_type_hint) and "bridge" not in families:
        families.append("bridge")
    if requires_counterpart(question, question_type_hint=schema.question_type_hint) and "counterpart" not in families:
        families.append("counterpart")
    if requires_shared_attribute(question, question_type_hint=schema.question_type_hint) and "shared_attribute" not in families:
        families.append("shared_attribute")

    return [family for family in families if family in SLOT_FAMILIES]
