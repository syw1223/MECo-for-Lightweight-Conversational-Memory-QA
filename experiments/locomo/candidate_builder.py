from __future__ import annotations

from dataclasses import dataclass, field, replace as dataclass_replace
import re
from typing import Any, Dict, List, Optional, Sequence

from compiler import CompiledEvidencePack
from consistency_critic import CritiqueResult
from evidence_schema import EvidenceItem


_TOKEN_PATTERN = re.compile(r"\b\w+\b")
_DATE_PATTERN = re.compile(
    r"\b(?:\d{4}|january|february|march|april|may|june|july|august|september|october|november|december|spring|summer|fall|autumn|winter)\b",
    re.IGNORECASE,
)
_VALUE_PATTERN = re.compile(
    r"\b\d+\b|\"[^\"]+\"|'[^']+'|\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b"
)


@dataclass
class CandidateBuildResult:
    repaired_pack: Optional[CompiledEvidencePack]
    build_applied: bool
    repair_mode: str = "none"
    build_actions: List[str] = field(default_factory=list)
    injected_evidence_ids: List[str] = field(default_factory=list)
    dropped_evidence_ids: List[str] = field(default_factory=list)
    critique_labels: List[str] = field(default_factory=list)
    repair_delta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "build_applied": self.build_applied,
            "repair_mode": self.repair_mode,
            "build_actions": list(self.build_actions),
            "injected_evidence_ids": list(self.injected_evidence_ids),
            "dropped_evidence_ids": list(self.dropped_evidence_ids),
            "critique_labels": list(self.critique_labels),
            "repair_delta": dict(self.repair_delta),
        }


def _token_length(text: str) -> int:
    return len(_TOKEN_PATTERN.findall(text))


def _question_tokens(question: str) -> set[str]:
    return {token.lower() for token in _TOKEN_PATTERN.findall(question) if len(token) > 1}


def _overlap(question_tokens: set[str], item: EvidenceItem) -> float:
    content_tokens = {token.lower() for token in _TOKEN_PATTERN.findall(item.content) if len(token) > 1}
    if not question_tokens or not content_tokens:
        return 0.0
    return len(question_tokens & content_tokens) / max(1, len(question_tokens))


def _is_value_item(item: EvidenceItem) -> bool:
    return bool(_VALUE_PATTERN.search(item.content))


def _is_time_item(item: EvidenceItem) -> bool:
    return bool(item.time_stamp) or bool(_DATE_PATTERN.search(item.content))


def _reorder_ids(
    selected_ids: List[str],
    injected_ids: List[str],
    critique: CritiqueResult,
) -> List[str]:
    if not injected_ids:
        return list(selected_ids)
    reordered = [evidence_id for evidence_id in selected_ids if evidence_id not in injected_ids]
    anchor_position = 1 if critique.target_slots else 2
    prefix = reordered[:anchor_position]
    suffix = reordered[anchor_position:]
    return prefix + list(injected_ids) + suffix


def build_repaired_candidate(
    *,
    question: str,
    compiled_pack: CompiledEvidencePack,
    candidate_pool: Sequence[EvidenceItem],
    critique: CritiqueResult,
    max_injections: int = 2,
) -> CandidateBuildResult:
    if not critique.need_repair:
        return CandidateBuildResult(
            repaired_pack=None,
            build_applied=False,
            repair_mode="none",
            critique_labels=list(critique.critique_labels),
        )

    selected_rows = [dict(row) for row in compiled_pack.selected_rows]
    candidate_row_lookup = {row.get("evidence_id"): dict(row) for row in compiled_pack.candidate_rows}
    item_lookup = {item.evidence_id: item for item in candidate_pool}
    selected_ids = [str(row.get("evidence_id")) for row in selected_rows if row.get("evidence_id")]
    selected_id_set = set(selected_ids)
    question_tokens = _question_tokens(question)
    token_budget = int(compiled_pack.truncation_meta.get("target_token_budget", 0))
    current_token_total = sum(int(row.get("token_length") or 0) for row in selected_rows)

    candidate_scores: List[tuple[float, EvidenceItem]] = []
    for item in candidate_pool:
        if item.evidence_id in selected_id_set:
            continue
        overlap = _overlap(question_tokens, item)
        if overlap < 0.05:
            continue

        score = float(item.fused_score if item.fused_score else item.score) + overlap
        if "S4_cold_store" in critique.preferred_sources and item.source == "S4_cold_store":
            score += 0.75
        if "exact_value" in critique.target_slots and _is_value_item(item):
            score += 0.75
        if "time_anchor" in critique.target_slots and _is_time_item(item):
            score += 0.75
        if score > 0:
            candidate_scores.append((score, item))

    candidate_scores.sort(reverse=True, key=lambda row: row[0])

    victim_rows = sorted(
        selected_rows,
        key=lambda row: (
            float(row.get("compile_score", 0.0)),
            int(row.get("selected_rank") or 10**9),
        ),
    )

    injected_ids: List[str] = []
    dropped_ids: List[str] = []
    injected_items: List[EvidenceItem] = []

    for _, item in candidate_scores:
        if len(injected_ids) >= max_injections:
            break
        item_tokens = _token_length(item.content)
        victim_row = next((row for row in victim_rows if row.get("evidence_id") not in dropped_ids), None)
        if victim_row is None:
            break
        victim_id = str(victim_row.get("evidence_id"))
        victim_tokens = int(victim_row.get("token_length") or 0)
        if token_budget > 0 and current_token_total - victim_tokens + item_tokens > token_budget + 20:
            continue

        injected_ids.append(item.evidence_id)
        dropped_ids.append(victim_id)
        injected_items.append(item)
        current_token_total = current_token_total - victim_tokens + item_tokens

    if not injected_ids:
        if critique.error_family in {"abstain", "partial_list", "facet_off_target"}:
            return CandidateBuildResult(
                repaired_pack=compiled_pack,
                build_applied=True,
                repair_mode=f"{critique.error_family}_repair",
                build_actions=["answer_mode_only"],
                injected_evidence_ids=[],
                dropped_evidence_ids=[],
                critique_labels=list(critique.critique_labels),
                repair_delta={
                    "pack_changed": False,
                    "answer_mode_only": True,
                    "repair_focus": list(critique.repair_focus),
                },
            )
        return CandidateBuildResult(
            repaired_pack=None,
            build_applied=False,
            repair_mode="none",
            critique_labels=list(critique.critique_labels),
        )

    new_selected_ids = [evidence_id for evidence_id in selected_ids if evidence_id not in dropped_ids]
    new_selected_ids.extend(injected_ids)
    new_selected_ids = _reorder_ids(new_selected_ids, injected_ids, critique)

    new_selected_rows: List[Dict[str, Any]] = []
    new_items: List[EvidenceItem] = []
    for rank, evidence_id in enumerate(new_selected_ids, start=1):
        item = item_lookup[evidence_id]
        row = dict(candidate_row_lookup.get(evidence_id, {}))
        row["evidence_id"] = evidence_id
        row["selected_rank"] = rank
        row["presented_rank"] = rank
        row["token_length"] = int(row.get("token_length") or _token_length(item.content))
        new_selected_rows.append(row)
        new_items.append(item)

    source_coverage: Dict[str, int] = {}
    session_coverage: List[str] = []
    for item in new_items:
        if item.source:
            source_coverage[item.source] = source_coverage.get(item.source, 0) + 1
        if item.session_id and item.session_id not in session_coverage:
            session_coverage.append(item.session_id)

    repaired_pack = dataclass_replace(
        compiled_pack,
        evidence_items=new_items,
        source_coverage=source_coverage,
        session_coverage=session_coverage,
        selected_rows=new_selected_rows,
        presented_rows=[dict(row) for row in new_selected_rows],
    )

    actions = ["inject_repaired_candidate", "promote_injected_evidence"]
    return CandidateBuildResult(
        repaired_pack=repaired_pack,
        build_applied=True,
        repair_mode=f"{critique.error_family}_repair" if critique.error_family != "none" else "generic_repair",
        build_actions=actions,
        injected_evidence_ids=injected_ids,
        dropped_evidence_ids=dropped_ids,
        critique_labels=list(critique.critique_labels),
        repair_delta={
            "pack_changed": True,
            "answer_mode_only": False,
            "repair_focus": list(critique.repair_focus),
            "preferred_sources": list(critique.preferred_sources),
        },
    )
