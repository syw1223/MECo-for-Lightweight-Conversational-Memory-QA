from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Sequence

from compiler import CompiledEvidencePack


GateAction = Literal[
    "PASS",
    "CORRECTION_ONLY",
    "SUPPORT_ONLY",
    "SUPPORT_THEN_CORRECTION",
]


@dataclass
class GateConfig:
    min_repair_score: float = 0.55
    min_support_score: float = 0.60
    min_correction_score: float = 0.60
    mixed_margin: float = 0.10
    min_candidate_repairability: float = 0.50
    min_swappable_tail_count: int = 1
    support_budget_bump: int = 150
    mixed_budget_bump: int = 200
    max_budget_bump: int = 250
    enable_budget_bump: bool = True
    debug: bool = False


@dataclass
class GateDecision:
    action: GateAction
    confidence: float
    reasons: List[str] = field(default_factory=list)
    support_score: float = 0.0
    correction_score: float = 0.0
    repairability_score: float = 0.0
    target_slots: List[str] = field(default_factory=list)
    preferred_sources: List[str] = field(default_factory=list)
    budget_bump: int = 0
    feature_snapshot: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "confidence": float(self.confidence),
            "reasons": list(self.reasons),
            "support_score": float(self.support_score),
            "correction_score": float(self.correction_score),
            "repairability_score": float(self.repairability_score),
            "target_slots": list(self.target_slots),
            "preferred_sources": list(self.preferred_sources),
            "budget_bump": int(self.budget_bump),
            "feature_snapshot": dict(self.feature_snapshot),
        }


def _dedupe(values: Sequence[str]) -> List[str]:
    output: List[str] = []
    for value in values:
        if value and value not in output:
            output.append(value)
    return output


def build_gate_features(
    *,
    question_type_hint: str,
    validation_report: Dict[str, Any],
    compiled_pack: CompiledEvidencePack,
) -> Dict[str, Any]:
    selected_source_dist = dict(validation_report.get("selected_source_dist", {}))
    candidate_source_dist = dict(validation_report.get("candidate_source_dist", {}))
    selected_session_dist = dict(validation_report.get("selected_session_dist", {}))
    candidate_session_dist = dict(validation_report.get("candidate_session_dist", {}))
    missing_slots = list(validation_report.get("missing_slots", []))
    missing_slot_families = list(validation_report.get("missing_slot_families", []))
    fillable_slots = list(validation_report.get("fillable_slots_in_candidate_pool", []))
    missing_slots_unfillable = list(validation_report.get("missing_slots_unfillable", []))

    candidate_alt_sources = [
        source_name
        for source_name in candidate_source_dist
        if source_name not in selected_source_dist
    ]
    candidate_alt_sessions = [
        session_name
        for session_name in candidate_session_dist
        if session_name not in selected_session_dist
    ]

    return {
        "question_type_hint": question_type_hint,
        "missing_slots": missing_slots,
        "missing_slot_families": missing_slot_families,
        "missing_slots_unfillable": missing_slots_unfillable,
        "fillable_slots_in_candidate_pool": fillable_slots,
        "slot_signals": dict(validation_report.get("slot_signals", {})),
        "required_slot_families": list(validation_report.get("required_slot_families", [])),
        "slot_weighted_gap": float(validation_report.get("slot_weighted_gap", 0.0)),
        "need_support": bool(validation_report.get("need_support", False)),
        "need_repack_hint": bool(validation_report.get("need_repack_hint", False)),
        "source_monoculture": bool(validation_report.get("source_monoculture", False)),
        "session_monoculture": bool(validation_report.get("session_monoculture", False)),
        "low_session_spread": bool(validation_report.get("low_session_spread", False)),
        "high_redundancy": bool(validation_report.get("high_redundancy", False)),
        "top_run_monoculture_len": int(validation_report.get("top_run_monoculture_len", 0)),
        "selected_source_entropy": float(validation_report.get("selected_source_entropy", 0.0)),
        "selected_session_entropy": float(validation_report.get("selected_session_entropy", 0.0)),
        "selected_count": int(validation_report.get("selected_count", len(compiled_pack.evidence_items))),
        "selected_token_count": int(validation_report.get("selected_token_count", 0)),
        "swappable_tail_count": int(validation_report.get("swappable_tail_count", 0)),
        "repairability_score": float(validation_report.get("repairability_score", 0.0)),
        "has_alt_source_candidate": bool(validation_report.get("has_alt_source_candidate", False)),
        "has_alt_session_candidate": bool(validation_report.get("has_alt_session_candidate", False)),
        "candidate_alt_sources": candidate_alt_sources,
        "candidate_alt_sessions": candidate_alt_sessions,
        "issues": list(validation_report.get("issues", [])),
        "selected_source_dist": selected_source_dist,
        "candidate_source_dist": candidate_source_dist,
        "selected_session_dist": selected_session_dist,
        "candidate_session_dist": candidate_session_dist,
    }


def compute_support_score(features: Dict[str, Any], cfg: GateConfig) -> float:
    missing_slots = list(features.get("missing_slots", []))
    missing_slot_families = set(features.get("missing_slot_families", []))
    missing_slots_unfillable = list(features.get("missing_slots_unfillable", []))
    slot_weighted_gap = float(features.get("slot_weighted_gap", 0.0))
    repairability_score = float(features.get("repairability_score", 0.0))

    score = 0.0
    score += 0.35 if bool(features.get("need_support", False)) else 0.0
    score += 0.25 * slot_weighted_gap
    score += 0.15 if missing_slots_unfillable else 0.0
    score += 0.10 if "exact_value" in missing_slot_families or "target_value_anchor" in missing_slots else 0.0
    score += 0.10 if "time_anchor" in missing_slot_families else 0.0
    score += 0.10 if "bridge" in missing_slot_families else 0.0
    score += 0.10 if "counterpart" in missing_slot_families else 0.0
    score -= 0.15 if repairability_score >= 0.65 else 0.0
    return min(max(score, 0.0), 1.0)


def compute_correction_score(features: Dict[str, Any], cfg: GateConfig) -> float:
    score = 0.0
    score += 0.20 if bool(features.get("need_repack_hint", False)) else 0.0
    score += 0.20 if bool(features.get("source_monoculture", False)) else 0.0
    score += 0.20 if bool(features.get("session_monoculture", False)) else 0.0
    score += 0.10 if bool(features.get("low_session_spread", False)) else 0.0
    score += 0.15 if bool(features.get("high_redundancy", False)) else 0.0
    score += 0.10 if int(features.get("top_run_monoculture_len", 0)) >= 3 else 0.0
    score += 0.15 if float(features.get("repairability_score", 0.0)) >= 0.60 else 0.0
    score -= 0.10 if list(features.get("missing_slots_unfillable", [])) else 0.0
    return min(max(score, 0.0), 1.0)


def infer_support_sources(target_slots: Sequence[str]) -> List[str]:
    sources: List[str] = []
    slot_set = set(target_slots)
    if {"exact_value", "time_anchor", "counterpart", "relative_relation"} & slot_set:
        sources.extend(["S4_cold_store", "S2_lightmem"])
    if {"bridge", "shared_attribute", "direct_support"} & slot_set:
        sources.extend(["S2_lightmem", "S4_cold_store"])
    if not sources:
        sources.extend(["S2_lightmem", "S4_cold_store"])
    return _dedupe(sources)


def infer_missing_sources(features: Dict[str, Any]) -> List[str]:
    preferred: List[str] = []
    if bool(features.get("source_monoculture", False)):
        preferred.extend(list(features.get("candidate_alt_sources", [])))
    if bool(features.get("session_monoculture", False)) and "S4_cold_store" not in preferred:
        preferred.append("S4_cold_store")
    if not preferred and bool(features.get("has_alt_source_candidate", False)):
        preferred.extend(list(features.get("candidate_alt_sources", [])))
    return _dedupe(preferred)


def decide_repair_action(
    *,
    question: str,
    question_type_hint: str,
    validation_report: Dict[str, Any],
    compiled_pack: CompiledEvidencePack,
    cfg: GateConfig,
) -> GateDecision:
    features = build_gate_features(
        question_type_hint=question_type_hint,
        validation_report=validation_report,
        compiled_pack=compiled_pack,
    )
    support_score = compute_support_score(features, cfg)
    correction_score = compute_correction_score(features, cfg)
    repairability_score = float(features.get("repairability_score", 0.0))

    reasons: List[str] = []
    action: GateAction = "PASS"
    budget_bump = 0
    target_slots = list(features.get("missing_slot_families", []))
    preferred_sources: List[str] = []

    if support_score < 0.45 and correction_score < 0.45:
        reasons.append("low_support_and_correction_signals")
    elif (
        correction_score >= cfg.min_correction_score
        and correction_score >= support_score + cfg.mixed_margin
        and repairability_score >= cfg.min_candidate_repairability
        and int(features.get("swappable_tail_count", 0)) >= cfg.min_swappable_tail_count
    ):
        action = "CORRECTION_ONLY"
        reasons.extend(["strong_structural_skew", "candidate_pool_repairable"])
        preferred_sources = infer_missing_sources(features)
    elif (
        support_score >= cfg.min_support_score
        and support_score >= correction_score + cfg.mixed_margin
        and (
            list(features.get("missing_slots_unfillable", []))
            or repairability_score < cfg.min_candidate_repairability
        )
    ):
        action = "SUPPORT_ONLY"
        reasons.extend(["evidence_gap_dominates", "candidate_pool_not_enough"])
        preferred_sources = infer_support_sources(target_slots)
        budget_bump = cfg.support_budget_bump if cfg.enable_budget_bump else 0
    elif (
        support_score >= cfg.min_support_score
        and correction_score >= cfg.min_correction_score
        and abs(support_score - correction_score) < cfg.mixed_margin
    ) or (
        bool(features.get("need_repack_hint", False))
        and bool(features.get("missing_slots", []))
        and repairability_score >= 0.55
    ):
        action = "SUPPORT_THEN_CORRECTION"
        reasons.append("mixed_gap_and_structure_issue")
        preferred_sources = infer_support_sources(target_slots)
        budget_bump = cfg.mixed_budget_bump if cfg.enable_budget_bump else 0
    else:
        reasons.append("insufficient_confident_repair_signal")

    confidence = max(support_score, correction_score)
    return GateDecision(
        action=action,
        confidence=confidence,
        reasons=reasons,
        support_score=support_score,
        correction_score=correction_score,
        repairability_score=repairability_score,
        target_slots=target_slots,
        preferred_sources=preferred_sources,
        budget_bump=min(budget_bump, cfg.max_budget_bump),
        feature_snapshot=features,
    )
