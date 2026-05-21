from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional
import math
import re
import time

from evidence_schema import EvidenceItem


_TOKEN_PATTERN = re.compile(r"\b\w+\b")
_WHITESPACE_PATTERN = re.compile(r"\s+")
_QUESTION_TEMPORAL_PATTERN = re.compile(r"\b(when|before|after|earliest|latest|first|last)\b", re.IGNORECASE)
_QUESTION_COMMONALITY_PATTERN = re.compile(r"\b(in common|both|shared|similarly|same)\b", re.IGNORECASE)
_QUESTION_PREFERENCE_PATTERN = re.compile(r"\b(enjoy|prefer|likely|personality|habit|favorite|favourite)\b", re.IGNORECASE)
_QUESTION_RELATION_PATTERN = re.compile(r"\b(based on|why|how|because|suggest|infer|kind of)\b", re.IGNORECASE)


def _tokenize(text: str) -> List[str]:
    return [token.lower() for token in _TOKEN_PATTERN.findall(text)]


def _token_set(text: str) -> set[str]:
    return set(_tokenize(text))


def _jaccard(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    union = tokens_a | tokens_b
    if not union:
        return 0.0
    return len(tokens_a & tokens_b) / len(union)


def _normalize_scores(values: List[float], default: float = 0.0) -> List[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if math.isclose(lo, hi):
        return [default for _ in values]
    scale = hi - lo
    return [(value - lo) / scale for value in values]


def _extract_entities(item: EvidenceItem) -> List[str]:
    entities: List[str] = []
    if item.speaker_name:
        entities.append(item.speaker_name)
    for token in re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b", item.content):
        if token not in entities:
            entities.append(token)
    return entities


def _content_preview(text: str, limit: int = 140) -> str:
    compact = _WHITESPACE_PATTERN.sub(" ", text.strip())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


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


@dataclass
class CompilerConfig:
    enabled: bool = False
    controller_mode: str = "threshold_led"
    selection_policy: str = "compile_score"
    presentation_policy: str = "selection_rank"
    coverage_mode: str = "soft_bonus"
    reranker_backend: str = "ce_minilm"
    reranker_model_path: str = ""
    reranker_device: str = "cpu"
    reranker_batch_size: int = 32
    max_evidence: int = 0
    target_selected_count: int = 0
    min_selected_count: int = 1
    target_token_budget: int = 0
    weak_floor_alpha: float = 0.15
    enable_adaptive_truncation: bool = False
    enable_coverage_rule: bool = False
    enable_redundancy_penalty: bool = False
    fusion_weight: float = 1.0
    reranker_weight: float = 1.0
    coverage_weight: float = 0.2
    redundancy_weight: float = 0.15
    conflict_weight: float = 0.15
    adaptive_alpha: float = 0.65
    debug: bool = False


@dataclass
class CompiledEvidencePack:
    question: str
    question_type_hint: str
    evidence_items: List[EvidenceItem]
    source_coverage: Dict[str, int]
    session_coverage: List[str]
    compile_scores: Dict[str, float]
    truncation_meta: Dict[str, Any]
    selected_rows: List[Dict[str, Any]] = field(default_factory=list)
    presented_rows: List[Dict[str, Any]] = field(default_factory=list)
    candidate_rows: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "question_type_hint": self.question_type_hint,
            "source_coverage": dict(self.source_coverage),
            "session_coverage": list(self.session_coverage),
            "compile_scores": dict(self.compile_scores),
            "truncation_meta": dict(self.truncation_meta),
            "selected_rows": [dict(row) for row in self.selected_rows],
            "presented_rows": [dict(row) for row in self.presented_rows],
            "candidate_rows": [dict(row) for row in self.candidate_rows],
        }


class BaseReranker:
    backend_name = "none"

    def score(self, question: str, evidence_items: List[EvidenceItem]) -> List[float]:
        raise NotImplementedError


class NoOpReranker(BaseReranker):
    backend_name = "none"

    def score(self, question: str, evidence_items: List[EvidenceItem]) -> List[float]:
        return [0.0 for _ in evidence_items]


class DebugHybridReranker(BaseReranker):
    backend_name = "hybrid_debug"

    def score(self, question: str, evidence_items: List[EvidenceItem]) -> List[float]:
        question_tokens = _token_set(question)
        scores: List[float] = []
        for item in evidence_items:
            content_tokens = _token_set(item.content)
            overlap = len(question_tokens & content_tokens)
            scores.append(float(overlap))
        return scores


class CrossEncoderReranker(BaseReranker):
    backend_name = "ce_minilm"

    def __init__(self, model_path: str, device: str = "cpu", batch_size: int = 32) -> None:
        from sentence_transformers.cross_encoder import CrossEncoder

        self.model_path = model_path
        self.batch_size = max(1, batch_size)
        self.model = CrossEncoder(model_path, device=device)

    def score(self, question: str, evidence_items: List[EvidenceItem]) -> List[float]:
        if not evidence_items:
            return []
        pairs = [(question, item.content) for item in evidence_items]
        outputs = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        return [float(value) for value in outputs]


def build_reranker(config: CompilerConfig) -> BaseReranker:
    if not config.enabled or config.reranker_backend == "none":
        return NoOpReranker()
    if config.reranker_backend == "hybrid_debug":
        return DebugHybridReranker()
    if config.reranker_backend == "ce_minilm":
        return CrossEncoderReranker(
            model_path=config.reranker_model_path,
            device=config.reranker_device,
            batch_size=config.reranker_batch_size,
        )
    raise ValueError(f"Unsupported reranker backend: {config.reranker_backend}")


def _coverage_bonus(
    question_type_hint: str,
    item: EvidenceItem,
    seen_sources: set[str],
    seen_sessions: set[str],
    seen_speakers: set[str],
    seen_entities: set[str],
) -> float:
    bonus = 0.0
    type_scale = {
        "direct": 0.35,
        "preference": 0.45,
        "temporal": 0.30,
        "commonality": 0.85,
        "relation-hop": 0.90,
    }.get(question_type_hint, 0.50)
    item_entities = _extract_entities(item)
    entity_gain = len([entity for entity in item_entities if entity not in seen_entities])

    if item.source and item.source not in seen_sources:
        bonus += 0.30
    if item.session_id and item.session_id not in seen_sessions:
        bonus += 0.22
    if item.speaker_name and item.speaker_name not in seen_speakers:
        bonus += 0.18
    if entity_gain > 0:
        bonus += min(0.20, 0.05 * entity_gain)

    if question_type_hint == "temporal" and item.time_stamp:
        bonus += 0.08
    if question_type_hint == "commonality" and item.speaker_name and item.speaker_name not in seen_speakers:
        bonus += 0.24
    if question_type_hint == "relation-hop" and item.session_id and item.session_id not in seen_sessions:
        bonus += 0.14

    return bonus * type_scale


def _estimated_token_length(item: EvidenceItem) -> int:
    return max(1, len(_tokenize(item.content)))


def _redundancy_value(item: EvidenceItem, selected_items: Iterable[EvidenceItem]) -> float:
    item_tokens = _token_set(item.content)
    overlaps = [_jaccard(item_tokens, _token_set(other.content)) for other in selected_items]
    return max(overlaps) if overlaps else 0.0


def _build_candidate_row(
    item: EvidenceItem,
    *,
    question_type_hint: str,
    raw_fusion_score: float,
    normalized_fusion_score: float,
    raw_ce_score: float,
    normalized_ce_score: float,
    base_score: float,
    coverage_bonus: float,
    redundancy_penalty: float,
    compile_score: float,
    passed_threshold: bool,
    dropped_by_threshold: bool,
    dropped_by_budget: bool,
    selected_rank: Optional[int],
) -> Dict[str, Any]:
    return {
        "evidence_id": item.evidence_id,
        "source": item.source,
        "speaker_name": item.speaker_name,
        "session_id": item.session_id,
        "time_stamp": item.time_stamp,
        "question_type_hint": question_type_hint,
        "content_preview": _content_preview(item.content),
        "raw_score": item.score,
        "fused_score": item.fused_score,
        "raw_fusion_score": raw_fusion_score,
        "normalized_fusion_score": normalized_fusion_score,
        "raw_ce_score": raw_ce_score,
        "normalized_ce_score": normalized_ce_score,
        "conflict_penalty": item.conflict_penalty,
        "base_score": base_score,
        "coverage_bonus": coverage_bonus,
        "redundancy_penalty": redundancy_penalty,
        "compile_score": compile_score,
        "passed_threshold": passed_threshold,
        "dropped_by_threshold": dropped_by_threshold,
        "dropped_by_budget": dropped_by_budget,
        "selected_rank": selected_rank,
        "token_length": len(_tokenize(item.content)),
        "entity_list": _extract_entities(item),
    }


def _parse_session_rank(session_id: Optional[str]) -> int:
    if not session_id:
        return 10 ** 9
    match = re.search(r"(\d+)", session_id)
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return 10 ** 9
    return 10 ** 9


def _parse_time_rank(time_stamp: Optional[str]) -> tuple[int, str]:
    if not time_stamp:
        return (1, "")
    normalized = time_stamp.strip().replace("Z", "+00:00")
    try:
        return (0, datetime.fromisoformat(normalized).isoformat())
    except ValueError:
        return (0, normalized)


def _presentation_bucket(item: EvidenceItem) -> int:
    if item.kind == "summary":
        return 0
    if item.kind == "memory":
        return 1
    if item.source == "S1_recent_raw":
        return 2
    if item.source == "S4_cold_store":
        return 3
    return 4


def _presentation_sort_key(
    item: EvidenceItem,
    row: Dict[str, Any],
    question_type_hint: str,
) -> tuple[Any, ...]:
    session_rank = _parse_session_rank(item.session_id)
    time_missing, time_rank = _parse_time_rank(item.time_stamp)
    selection_rank = int(row.get("selected_rank") or 10 ** 9)
    compile_score = -float(row.get("compile_score", 0.0))
    bucket = _presentation_bucket(item)
    if question_type_hint == "temporal":
        return (bucket, session_rank, time_missing, time_rank, compile_score, selection_rank)
    return (bucket, session_rank, compile_score, time_missing, time_rank, selection_rank)


def _apply_presentation_policy(
    selected_items: List[EvidenceItem],
    selected_rows: List[Dict[str, Any]],
    *,
    question_type_hint: str,
    policy: str,
) -> tuple[List[EvidenceItem], List[Dict[str, Any]]]:
    if policy == "selection_rank":
        return list(selected_items), [dict(row) for row in selected_rows]

    if policy != "session_temporal":
        raise ValueError(f"Unsupported presentation policy: {policy}")

    indexed_rows = {item.evidence_id: dict(row) for item, row in zip(selected_items, selected_rows)}
    reordered_items = sorted(
        selected_items,
        key=lambda item: _presentation_sort_key(
            item,
            indexed_rows[item.evidence_id],
            question_type_hint,
        ),
    )
    reordered_rows = [indexed_rows[item.evidence_id] for item in reordered_items]
    for rank, row in enumerate(reordered_rows, start=1):
        row["presented_rank"] = rank
    return reordered_items, reordered_rows


def _select_with_budget(
    *,
    candidate_pool: List[EvidenceItem],
    candidate_order: List[int],
    question_type_hint: str,
    config: CompilerConfig,
    raw_fusion_scores: List[float],
    normalized_fusion_scores: List[float],
    raw_ce_scores: List[float],
    normalized_ce_scores: List[float],
    base_scores: List[float],
    max_items: int,
    min_selected_count: int,
    target_token_budget: int,
    floor_threshold: float,
    use_floor_after_min: bool,
) -> tuple[List[int], List[EvidenceItem], List[Dict[str, Any]], Dict[str, float], int]:
    selected_indices: List[int] = []
    selected_items: List[EvidenceItem] = []
    selected_rows: List[Dict[str, Any]] = []
    compile_scores: Dict[str, float] = {}

    seen_sources: set[str] = set()
    seen_sessions: set[str] = set()
    seen_speakers: set[str] = set()
    seen_entities: set[str] = set()
    selected_token_total = 0

    remaining_indices = list(candidate_order)
    while remaining_indices and len(selected_indices) < max_items:
        best_index: Optional[int] = None
        best_compile_score = float("-inf")
        best_coverage_bonus = 0.0
        best_redundancy_penalty = 0.0

        for index in remaining_indices:
            item = candidate_pool[index]
            token_length = _estimated_token_length(item)
            if (
                target_token_budget > 0
                and len(selected_indices) >= min_selected_count
                and selected_token_total + token_length > target_token_budget
            ):
                continue

            if (
                use_floor_after_min
                and len(selected_indices) >= min_selected_count
                and floor_threshold >= 0
                and base_scores[index] < floor_threshold
            ):
                continue

            coverage_bonus = 0.0
            if config.enabled and config.enable_coverage_rule:
                coverage_bonus = config.coverage_weight * _coverage_bonus(
                    question_type_hint=question_type_hint,
                    item=item,
                    seen_sources=seen_sources,
                    seen_sessions=seen_sessions,
                    seen_speakers=seen_speakers,
                    seen_entities=seen_entities,
                )

            redundancy_penalty = 0.0
            if config.enabled and config.enable_redundancy_penalty:
                redundancy_penalty = config.redundancy_weight * _redundancy_value(item, selected_items)

            compile_score = base_scores[index] + coverage_bonus - redundancy_penalty
            if compile_score > best_compile_score:
                best_index = index
                best_compile_score = compile_score
                best_coverage_bonus = coverage_bonus
                best_redundancy_penalty = redundancy_penalty

        if best_index is None:
            break

        selected_indices.append(best_index)
        selected_item = candidate_pool[best_index]
        selected_items.append(selected_item)
        selected_token_total += _estimated_token_length(selected_item)
        compile_scores[selected_item.evidence_id] = best_compile_score
        selected_rows.append(
            _build_candidate_row(
                selected_item,
                question_type_hint=question_type_hint,
                raw_fusion_score=raw_fusion_scores[best_index],
                normalized_fusion_score=normalized_fusion_scores[best_index],
                raw_ce_score=raw_ce_scores[best_index],
                normalized_ce_score=normalized_ce_scores[best_index],
                base_score=base_scores[best_index],
                coverage_bonus=best_coverage_bonus,
                redundancy_penalty=best_redundancy_penalty,
                compile_score=best_compile_score,
                passed_threshold=floor_threshold < 0 or base_scores[best_index] >= floor_threshold,
                dropped_by_threshold=False,
                dropped_by_budget=False,
                selected_rank=len(selected_indices),
            )
        )
        if selected_item.source:
            seen_sources.add(selected_item.source)
        if selected_item.session_id:
            seen_sessions.add(selected_item.session_id)
        if selected_item.speaker_name:
            seen_speakers.add(selected_item.speaker_name)
        seen_entities.update(_extract_entities(selected_item))
        remaining_indices.remove(best_index)

    return selected_indices, selected_items, selected_rows, compile_scores, selected_token_total


def compile_evidence_pack(
    question: str,
    candidate_pool: List[EvidenceItem],
    config: CompilerConfig,
    reranker: Optional[BaseReranker] = None,
) -> CompiledEvidencePack:
    compiler_start = time.perf_counter()
    question_type_hint = infer_question_type_hint(question)

    if not candidate_pool:
        return CompiledEvidencePack(
            question=question,
            question_type_hint=question_type_hint,
            evidence_items=[],
            source_coverage={},
            session_coverage=[],
            compile_scores={},
            truncation_meta={
                "compiler_enabled": config.enabled,
                "selection_policy": config.selection_policy,
                "presentation_policy": config.presentation_policy,
                "coverage_mode": config.coverage_mode,
                "candidate_pool_size": 0,
                "selected_count": 0,
                "selected_token_count": 0,
            },
        )

    if reranker is None:
        reranker = build_reranker(config)

    raw_fusion_scores = [float(item.fused_score if item.fused_score else item.score) for item in candidate_pool]
    reranker_start = time.perf_counter()
    raw_ce_scores = reranker.score(question, candidate_pool) if config.enabled else [0.0 for _ in candidate_pool]
    reranker_wall_clock = time.perf_counter() - reranker_start
    normalized_fusion_scores = _normalize_scores(raw_fusion_scores, default=1.0)
    normalized_ce_scores = _normalize_scores(raw_ce_scores, default=0.0)
    normalized_conflict_scores = _normalize_scores(
        [max(0.0, float(item.conflict_penalty)) for item in candidate_pool],
        default=0.0,
    )

    base_scores: List[float] = []
    for fusion_value, ce_value, conflict_value in zip(
        normalized_fusion_scores,
        normalized_ce_scores,
        normalized_conflict_scores,
    ):
        base_scores.append(
            (config.fusion_weight * fusion_value)
            + (config.reranker_weight * ce_value)
            - (config.conflict_weight * conflict_value)
        )

    max_items = config.target_selected_count if config.target_selected_count > 0 else config.max_evidence
    if max_items <= 0:
        max_items = len(candidate_pool)
    max_items = max(1, min(max_items, len(candidate_pool)))
    min_selected_count = max(1, min(config.min_selected_count, max_items))
    target_token_budget = max(0, config.target_token_budget)

    controller_mode = config.controller_mode if config.enabled else "pure_topk"
    if controller_mode not in {"threshold_led", "pure_topk", "budget_first_weak_floor", "pure_token_budget"}:
        raise ValueError(f"Unsupported controller mode: {controller_mode}")

    sorted_indices = sorted(
        range(len(candidate_pool)),
        key=lambda index: base_scores[index],
        reverse=True,
    )

    adaptive_threshold = -1.0
    weak_floor_threshold = -1.0
    if controller_mode == "threshold_led" and config.enabled and config.enable_adaptive_truncation and base_scores:
        adaptive_threshold = config.adaptive_alpha * max(base_scores)
    if controller_mode == "budget_first_weak_floor" and config.enabled and base_scores:
        weak_floor_threshold = config.weak_floor_alpha * max(base_scores)

    if controller_mode == "threshold_led":
        candidate_order = [
            index for index in sorted_indices
            if adaptive_threshold < 0 or base_scores[index] >= adaptive_threshold
        ]
        if not candidate_order:
            candidate_order = sorted_indices[:max_items]
        threshold_indices = list(candidate_order)
        floor_threshold = adaptive_threshold
        use_floor_after_min = False
    else:
        candidate_order = list(sorted_indices)
        threshold_indices = (
            [
                index for index in sorted_indices
                if weak_floor_threshold < 0 or base_scores[index] >= weak_floor_threshold
            ]
            if controller_mode == "budget_first_weak_floor"
            else list(sorted_indices)
        )
        floor_threshold = weak_floor_threshold if controller_mode == "budget_first_weak_floor" else -1.0
        use_floor_after_min = controller_mode == "budget_first_weak_floor"

    count_limit = max_items
    if controller_mode == "pure_token_budget" and config.target_selected_count <= 0:
        count_limit = len(candidate_pool)

    (
        selected_indices,
        selected_items,
        selected_rows,
        compile_scores,
        selected_token_total,
    ) = _select_with_budget(
        candidate_pool=candidate_pool,
        candidate_order=candidate_order,
        question_type_hint=question_type_hint,
        config=config,
        raw_fusion_scores=raw_fusion_scores,
        normalized_fusion_scores=normalized_fusion_scores,
        raw_ce_scores=raw_ce_scores,
        normalized_ce_scores=normalized_ce_scores,
        base_scores=base_scores,
        max_items=count_limit,
        min_selected_count=min_selected_count,
        target_token_budget=target_token_budget,
        floor_threshold=floor_threshold,
        use_floor_after_min=use_floor_after_min,
    )

    selected_rank_by_index = {index: rank for rank, index in enumerate(selected_indices, start=1)}
    selected_index_set = set(selected_indices)
    threshold_index_set = set(threshold_indices)
    candidate_rows: List[Dict[str, Any]] = []
    for index, item in enumerate(candidate_pool):
        coverage_bonus = 0.0
        redundancy_penalty = 0.0
        compile_score = base_scores[index]
        if index in selected_rank_by_index:
            matched_row = selected_rows[selected_rank_by_index[index] - 1]
            coverage_bonus = float(matched_row["coverage_bonus"])
            redundancy_penalty = float(matched_row["redundancy_penalty"])
            compile_score = float(matched_row["compile_score"])
            compile_scores[item.evidence_id] = compile_score
        candidate_rows.append(
            _build_candidate_row(
                item,
                question_type_hint=question_type_hint,
                raw_fusion_score=raw_fusion_scores[index],
                normalized_fusion_score=normalized_fusion_scores[index],
                raw_ce_score=raw_ce_scores[index],
                normalized_ce_score=normalized_ce_scores[index],
                base_score=base_scores[index],
                coverage_bonus=coverage_bonus,
                redundancy_penalty=redundancy_penalty,
                compile_score=compile_score,
                passed_threshold=index in threshold_index_set,
                dropped_by_threshold=index not in selected_index_set and index not in threshold_index_set,
                dropped_by_budget=index not in selected_index_set and index in threshold_index_set,
                selected_rank=selected_rank_by_index.get(index),
            )
        )

    source_coverage: Dict[str, int] = {}
    for item in selected_items:
        source_coverage[item.source] = source_coverage.get(item.source, 0) + 1

    session_coverage = sorted(
        {item.session_id for item in selected_items if item.session_id},
        key=lambda value: value or "",
    )
    max_compile_score = max(compile_scores.values()) if compile_scores else 0.0
    candidate_rows.sort(key=lambda row: float(row["compile_score"]), reverse=True)
    pre_threshold_count = len(candidate_pool)
    post_threshold_count = len(threshold_indices)
    dropped_by_threshold_count = max(0, pre_threshold_count - post_threshold_count)
    dropped_by_budget_count = max(0, post_threshold_count - len(selected_items))

    presented_items, presented_rows = _apply_presentation_policy(
        selected_items if config.enabled else list(candidate_pool)[:max_items],
        selected_rows if config.enabled else candidate_rows[:max_items],
        question_type_hint=question_type_hint,
        policy=config.presentation_policy,
    )
    compiler_wall_clock = time.perf_counter() - compiler_start

    return CompiledEvidencePack(
        question=question,
        question_type_hint=question_type_hint,
        evidence_items=presented_items,
        source_coverage=source_coverage,
        session_coverage=session_coverage,
        compile_scores=compile_scores,
        truncation_meta={
            "compiler_enabled": config.enabled,
            "controller_mode": controller_mode,
            "selection_policy": config.selection_policy,
            "presentation_policy": config.presentation_policy,
            "coverage_mode": config.coverage_mode,
            "candidate_pool_size": len(candidate_pool),
            "pre_threshold_count": pre_threshold_count,
            "post_threshold_count": post_threshold_count,
            "selected_count": len(selected_items) if config.enabled else min(len(candidate_pool), max_items),
            "presented_count": len(presented_items),
            "selected_token_count": selected_token_total if config.enabled else sum(
                _estimated_token_length(item) for item in presented_items
            ),
            "dropped_by_threshold_count": dropped_by_threshold_count,
            "dropped_by_budget_count": dropped_by_budget_count,
            "adaptive_threshold": adaptive_threshold,
            "weak_floor_threshold": weak_floor_threshold,
            "adaptive_truncation_applied": bool(
                controller_mode == "threshold_led" and config.enabled and config.enable_adaptive_truncation
            ),
            "target_selected_count": config.target_selected_count,
            "min_selected_count": min_selected_count,
            "target_token_budget": target_token_budget,
            "max_base_score": max(base_scores) if base_scores else 0.0,
            "max_compile_score": max_compile_score,
            "reranker_backend": reranker.backend_name,
            "reranker_wall_clock": reranker_wall_clock,
            "compiler_wall_clock": compiler_wall_clock,
        },
        selected_rows=selected_rows if config.enabled else candidate_rows[:max_items],
        presented_rows=presented_rows,
        candidate_rows=candidate_rows,
    )
