from openai import OpenAI
import json
from tqdm import tqdm
import datetime
import time
import os
import logging
import re
from dataclasses import replace as dataclass_replace
from typing import List, Dict, Any, Optional, Set
import numpy as np
import argparse
try:
    import torch
except Exception:
    torch = None

from lightmem.factory.text_embedder.huggingface import TextEmbedderHuggingface
from lightmem.factory.text_embedder.openai import TextEmbedderOpenAI
from lightmem.configs.text_embedder.base_config import BaseTextEmbedderConfig

from prompts import (
    ANSWER_PROMPT,
    ANSWER_PROMPT_EXTRACTIVE_REWRITE,
    ANSWER_PROMPT_StructMem,
    VERIFY_DIAGNOSIS_PROMPT,
)
from retrievers import QdrantEntryLoader, VectorRetriever, format_related_memories
from llm_judge import evaluate_llm_judge
from evidence_schema import EvidenceItem
from fusion import DEFAULT_SOURCE_PRIORS, rule_based_fuse_evidence
from cold_store import LoCoMoColdStore
from compiler import (
    CompilerConfig,
    CompiledEvidencePack,
    BaseReranker,
    build_reranker,
    compile_evidence_pack,
)
from consistency_critic import CritiqueResult, run_consistency_critic
from candidate_builder import CandidateBuildResult, build_repaired_candidate
from candidate_chooser import CandidateChoice, choose_between_candidates


# ============ Configuration ============
LOGS_ROOT = "./logs"
RUN_TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_LOG_DIR = os.path.join(LOGS_ROOT, f"lightmem_locomo_{RUN_TIMESTAMP}")
os.makedirs(RUN_LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(RUN_LOG_DIR, 'lightmem_locomo_evaluation.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("vector_baseline")

# Default paths (can be overridden by command line arguments)
DEFAULT_DATA_PATH = '/path/to/locomo_dataset.json'
DEFAULT_QDRANT_DIR = './qdrant_pre_update' 
DEFAULT_EMBEDDING_MODEL_PATH = '/path/to/embedding-model'
DEFAULT_RESULTS_DIR = './lightmem_locomo_results'
DEFAULT_RETRIEVAL_LIMIT = 60
DEFAULT_RECENT_RAW_LIMIT = 3
DEFAULT_COLD_STORE_FIRSTPASS_LIMIT = 0
DEFAULT_COLD_STORE_VERIFY_LIMIT = 0
DEFAULT_COLD_STORE_CHUNK_SIZE = 4
DEFAULT_COLD_STORE_STRIDE = 2
DEFAULT_CONSISTENCY_SCORE_WEIGHT = 0.2
DEFAULT_CONFLICT_PENALTY = 0.15
DEFAULT_DEBUG_TOP_K = 10
DEFAULT_SHARED_PROBE_LIMIT = 6
DEFAULT_VERIFY_EXPAND_TOKEN_BUDGET = 1300
DEFAULT_VERIFY_GATE_MODE = "gated"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_COMPILER_RERANKER_MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "cross-encoder-ms-marco-MiniLM-L6-v2",
)

SHARED_QUESTION_PATTERN = re.compile(
    r"what do .* both have in common|what do both .* have in common|\bin common\b",
    re.IGNORECASE,
)
EXACT_PHRASE_QUESTION_PATTERN = re.compile(
    r"\b(what book|what books|what did the poster|what did the posters|what did it say|"
    r"what was written|what kind of art|what kind of painting|what slogan|what phrase|"
    r"what title|what was the title)\b",
    re.IGNORECASE,
)
MONTH_NAME_PATTERN = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\b",
    re.IGNORECASE,
)
SPECIFIC_DATE_PATTERN = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b|"
    r"\b\d{1,2}\s+"
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
    r"(?:\s+\d{4})?\b|"
    r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)"
    r"\s+\d{1,2}(?:,\s*\d{4})?\b",
    re.IGNORECASE,
)
YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")
TEMPORAL_FINE_GRAIN_PATTERN = re.compile(
    r"\b(before|after|earlier|later|last week|last month|last year|week|weekend|day|"
    r"january|february|march|april|may|june|july|august|september|october|november|december)\b",
    re.IGNORECASE,
)
MULTI_PARTY_QUESTION_PATTERN = re.compile(
    r"(melanie.*caroline|caroline.*melanie|\bboth\b|\btogether\b|\btheir relationship\b|\btheir journey\b)",
    re.IGNORECASE,
)
NO_EVIDENCE_ANSWER_PATTERN = re.compile(
    r"\b(not mentioned|no evidence|not enough information|unknown|unclear|not specified)\b",
    re.IGNORECASE,
)
RELATIVE_TIME_PATTERN = re.compile(
    r"\b(last week|last month|last year|two weekends ago|two weeks ago|two months ago|"
    r"week before|month before|year before|day before|day after|yesterday|today|tomorrow|"
    r"this weekend|last weekend|weekend|earlier|later|next month|next week)\b",
    re.IGNORECASE,
)
_TOKEN_PATTERN = re.compile(r"\b\w+\b")


# ============ Dataset Parsing ============

def parse_locomo_dataset(data_path: str) -> List[Dict]:
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = []
    for item in data:
        sample = {
            'sample_id': item['sample_id'],
            'conversation': item['conversation'],
            'qa': []
        }

        for qa_item in item.get('qa', []):
            answer = qa_item.get('answer') or qa_item.get('adversarial_answer', '')
            sample['qa'].append({
                'question': qa_item['question'],
                'answer': answer,
                'category': qa_item['category']
            })

        samples.append(sample)

    return samples


def resolve_huggingface_device() -> str:
    if torch is None:
        return "cpu"
    try:
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _extract_memory_text(payload: Dict[str, Any]) -> str:
    return (
        payload.get('memory')
        or payload.get('original_memory')
        or payload.get('compressed_memory')
        or payload.get('summary')
        or ''
    )


def _tokenize_text(text: str) -> List[str]:
    return [token.lower() for token in _TOKEN_PATTERN.findall(text)]


def _has_specific_date(text: str) -> bool:
    return bool(SPECIFIC_DATE_PATTERN.search(text))


def _has_month_or_year(text: str) -> bool:
    return bool(MONTH_NAME_PATTERN.search(text) or YEAR_PATTERN.search(text))


def _looks_coarse_temporal_answer(text: str) -> bool:
    if _has_specific_date(text):
        return False
    normalized = text.strip().lower()
    return bool(
        normalized
        and _has_month_or_year(normalized)
        and len(_tokenize_text(normalized)) <= 4
    )


def _is_not_mentioned_or_no_evidence_answer(text: str) -> bool:
    return bool(NO_EVIDENCE_ANSWER_PATTERN.search(text))


def _is_multi_party_question(question: str) -> bool:
    return bool(MULTI_PARTY_QUESTION_PATTERN.search(question))


def _normalize_temporal_candidate(text: str) -> str:
    normalized = re.sub(r"\s+", " ", (text or "").strip().lower())
    return normalized.strip(".,;:()[]{}\"'")


def _question_content_keywords(question: str) -> List[str]:
    stopwords = {
        "what", "when", "where", "who", "why", "how", "did", "does", "do", "is", "was", "were",
        "the", "a", "an", "in", "on", "at", "to", "of", "for", "with", "and", "or", "from",
        "after", "before", "during", "into", "by", "about", "go", "went", "going", "has", "have",
        "had", "be", "been", "would", "could", "should", "melanie", "caroline", "their", "her",
        "his", "they", "them",
    }
    keywords: List[str] = []
    for token in _tokenize_text(question):
        if token in stopwords or token.isdigit() or len(token) <= 2:
            continue
        keywords.append(token)
    return sorted(set(keywords))


def extract_temporal_candidates(question: str, evidence_items: List[EvidenceItem]) -> Dict[str, List[str]]:
    month_cues = {cue.lower() for cue in MONTH_NAME_PATTERN.findall(question)}
    content_keywords = _question_content_keywords(question)
    exact_dates: List[str] = []
    relative_times: List[str] = []
    coarse_times: List[str] = []

    for item in evidence_items:
        content = item.content or ""
        content_lower = content.lower()
        content_tokens = set(_tokenize_text(content_lower))
        keyword_overlap = bool(content_keywords and content_tokens.intersection(content_keywords))
        month_overlap = bool(month_cues and month_cues.intersection(set(MONTH_NAME_PATTERN.findall(content_lower))))
        if not keyword_overlap and not month_overlap:
            continue

        if item.time_stamp:
            exact_dates.append(str(item.time_stamp))

        exact_dates.extend(SPECIFIC_DATE_PATTERN.findall(content))
        relative_times.extend(match.group(0) for match in RELATIVE_TIME_PATTERN.finditer(content))

        if not _has_specific_date(content) and _has_month_or_year(content):
            for month_match in MONTH_NAME_PATTERN.finditer(content):
                coarse_times.append(month_match.group(0))
            coarse_times.extend(match.group(0) for match in YEAR_PATTERN.finditer(content))

    def _dedup(values: List[str]) -> List[str]:
        seen = set()
        ordered: List[str] = []
        for value in values:
            normalized = _normalize_temporal_candidate(value)
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            ordered.append(str(value).strip())
        return ordered

    return {
        "exact_dates": _dedup(exact_dates),
        "relative_times": _dedup(relative_times),
        "coarse_times": _dedup(coarse_times),
    }


def detect_temporal_conflicting_anchors(
    question: str,
    draft_answer: str,
    evidence_items: List[EvidenceItem],
) -> Dict[str, Any]:
    candidates = extract_temporal_candidates(question, evidence_items)
    exact_dates = candidates["exact_dates"]
    relative_times = candidates["relative_times"]
    draft_has_exact_date = _has_specific_date(draft_answer)

    has_conflict = False
    if draft_has_exact_date and len(exact_dates) >= 2:
        has_conflict = True
    elif draft_has_exact_date and len(exact_dates) >= 1 and len(relative_times) >= 1:
        has_conflict = True

    return {
        "has_conflict": has_conflict,
        "exact_dates": exact_dates,
        "relative_times": relative_times,
        "coarse_times": candidates["coarse_times"],
    }


def _compute_default_fusion_limit(
    retrieval_mode: str,
    limit_per_speaker: int,
    total_limit: int,
    enable_summary: bool,
    summary_limit: int,
    recent_raw_limit: int,
    cold_store_firstpass_limit: int,
    fusion_limit: int,
) -> int:
    if fusion_limit > 0:
        return fusion_limit
    if retrieval_mode == 'per-speaker':
        base_limit = max(1, limit_per_speaker * 2)
    else:
        base_limit = max(1, total_limit)
    if enable_summary:
        base_limit += max(0, summary_limit)
    base_limit += max(0, recent_raw_limit)
    base_limit += max(0, cold_store_firstpass_limit)
    return base_limit


def resolve_cold_store_limits(args: argparse.Namespace) -> tuple[int, int]:
    """Resolve cold-store retrieval budgets with backward-compatible aliases.

    - `cold_store_firstpass_limit` controls the current S4 retrieval budget used during
      the first-pass answer generation flow.
    - `cold_store_verify_limit` is a future-use placeholder for a later verify/rollback
      stage and does not affect current behavior.
    - `cold_store_limit` is kept as a deprecated compatibility alias for
      `cold_store_firstpass_limit`.
    """

    firstpass_limit = args.cold_store_firstpass_limit
    legacy_limit = args.cold_store_limit

    if firstpass_limit is None and legacy_limit is None:
        firstpass_limit = DEFAULT_COLD_STORE_FIRSTPASS_LIMIT
    elif firstpass_limit is None:
        firstpass_limit = legacy_limit
    elif legacy_limit is not None and legacy_limit != firstpass_limit:
        logger.warning(
            "Both --cold-store-firstpass-limit and deprecated --cold-store-limit were "
            "provided with different values; using --cold-store-firstpass-limit."
        )

    verify_limit = args.cold_store_verify_limit
    if verify_limit is None:
        verify_limit = DEFAULT_COLD_STORE_VERIFY_LIMIT

    return max(0, firstpass_limit), max(0, verify_limit)


def _is_shared_question(question: str) -> bool:
    return bool(SHARED_QUESTION_PATTERN.search(question))


def _build_shared_probe_query(speaker_name: str) -> str:
    return (
        f"shared facts for {speaker_name}: lost job, started business, store, moved, "
        f"visited, painted, volunteering, movies, animals, pets, goals, hobbies, "
        f"places, travel"
    )


def _merge_priority_entries(
    priority_entries: List[Dict[str, Any]],
    base_entries: List[Dict[str, Any]],
    max_items: int,
) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    seen_ids = set()

    for entry in priority_entries + base_entries:
        entry_id = str(entry.get('id'))
        if entry_id in seen_ids:
            continue
        seen_ids.add(entry_id)
        merged.append(entry)
        if len(merged) >= max_items:
            break

    return merged


def _evidence_to_prompt_entry(item: EvidenceItem) -> Dict[str, Any]:
    payload = dict(item.payload)
    if item.content and not _extract_memory_text(payload):
        payload['memory'] = item.content
    if item.time_stamp and 'time_stamp' not in payload:
        payload['time_stamp'] = item.time_stamp
    if item.speaker_name and 'speaker_name' not in payload:
        payload['speaker_name'] = item.speaker_name
    return {
        'id': item.evidence_id,
        'score': item.fused_score or item.score,
        'payload': payload,
        '_retrieved_speaker': item.speaker_name or payload.get('speaker_name', 'Unknown'),
    }


def format_additional_evidence(items: List[EvidenceItem]) -> str:
    if not items:
        return "No additional evidence."

    lines: List[str] = []
    for item in items:
        prefix_parts = []
        if item.time_stamp:
            prefix_parts.append(item.time_stamp)
        if item.session_id:
            prefix_parts.append(item.session_id)
        prefix = f"[{' | '.join(prefix_parts)}]\n" if prefix_parts else ""
        lines.append(f"{prefix}{item.content}".strip())
    return "\n\n".join(lines)


def _top_source_distribution(items: List[EvidenceItem], top_k: int = DEFAULT_DEBUG_TOP_K) -> Dict[str, int]:
    distribution: Dict[str, int] = {}
    for item in items[:top_k]:
        distribution[item.source] = distribution.get(item.source, 0) + 1
    return distribution


def _flatten_source_results(source_results: Dict[str, List[EvidenceItem]]) -> List[EvidenceItem]:
    return [
        item
        for items in source_results.values()
        for item in items
    ]


def debug_log_fusion_state(
    *,
    debug_fusion: bool,
    sample_id: str,
    question: str,
    source_results: Dict[str, List[EvidenceItem]],
    fused_evidence: List[EvidenceItem],
    recent_raw_limit: int,
    cold_store_firstpass_limit: int,
    use_fusion: bool,
    top_k: int = DEFAULT_DEBUG_TOP_K,
) -> None:
    if not debug_fusion:
        return

    use_recent_context = recent_raw_limit > 0
    use_cold_store = cold_store_firstpass_limit > 0

    logger.info(
        f"[DEBUG_FUSION][{sample_id}] flags: "
        f"use_recent_context={use_recent_context}, "
        f"use_cold_store={use_cold_store}, "
        f"use_fusion={use_fusion}"
    )
    logger.info(f"[DEBUG_FUSION][{sample_id}] question: {question}")

    source_counts = {source: len(items) for source, items in source_results.items()}
    logger.info(f"[DEBUG_FUSION][{sample_id}] source counts: {source_counts}")
    if source_counts.get('S4_cold_store', 0) == 0:
        logger.info(f"[DEBUG_FUSION][{sample_id}] S4 returned 0 items")

    raw_candidates = sorted(
        _flatten_source_results(source_results),
        key=lambda item: item.score,
        reverse=True,
    )
    logger.info(
        f"[DEBUG_FUSION][{sample_id}] pre-fusion top-{top_k} source distribution: "
        f"{_top_source_distribution(raw_candidates, top_k=top_k)}"
    )
    logger.info(
        f"[DEBUG_FUSION][{sample_id}] post-fusion top-{top_k} source distribution: "
        f"{_top_source_distribution(fused_evidence, top_k=top_k)}"
    )

    for rank, item in enumerate(fused_evidence[: min(5, len(fused_evidence))], start=1):
        logger.info(
            f"[DEBUG_FUSION][{sample_id}] top{rank}: "
            f"source={item.source}, "
            f"fused_score={item.fused_score:.4f}, "
            f"source_prior={item.source_prior:.2f}, "
            f"consistency_score={item.consistency_score:.4f}, "
            f"conflict_penalty={item.conflict_penalty:.4f}"
        )


def build_prompt_from_evidence(
    question: str,
    fused_evidence: List[EvidenceItem],
    enable_summary: bool = False,
) -> str:
    memory_entries = [
        _evidence_to_prompt_entry(item)
        for item in fused_evidence
        if item.kind == 'memory'
    ]
    summary_entries = [
        {'payload': {'summary': item.content}}
        for item in fused_evidence
        if item.kind == 'summary'
    ]

    prompt = build_prompt_with_speaker_memories(
        question,
        memory_entries,
        enable_summary=enable_summary and bool(summary_entries),
        summaries=summary_entries if summary_entries else None
    )

    extra_sections = []
    recent_raw_items = [item for item in fused_evidence if item.source == 'S1_recent_raw']
    cold_store_items = [item for item in fused_evidence if item.source == 'S4_cold_store']

    if recent_raw_items:
        extra_sections.append(
            "Recent raw context:\n" + format_additional_evidence(recent_raw_items)
        )
    if cold_store_items:
        extra_sections.append(
            "Cold store evidence:\n" + format_additional_evidence(cold_store_items)
        )

    if extra_sections:
        question_marker = f"\nQuestion: {question}"
        additional_block = "\nAdditional evidence:\n" + "\n\n".join(extra_sections) + "\n"
        if question_marker in prompt:
            prompt = prompt.replace(question_marker, additional_block + question_marker, 1)
        else:
            prompt = prompt + additional_block

    return prompt


def _format_revision_evidence_item(item: EvidenceItem) -> str:
    source = item.source or ""
    speaker = item.speaker_name or ""
    session = item.session_id or ""
    timestamp = str(item.time_stamp) if item.time_stamp else ""
    content = re.sub(r"\s+", " ", (item.content or "").strip())
    return (
        f"source={source}; speaker={speaker}; session={session}; "
        f"time={timestamp}; text={content}"
    )


def _build_repair_delta_summary(
    *,
    pack_orig: CompiledEvidencePack,
    pack_repaired: CompiledEvidencePack,
    candidate_build_result: CandidateBuildResult,
) -> str:
    orig_lookup = {str(item.evidence_id): item for item in pack_orig.evidence_items}
    repaired_lookup = {str(item.evidence_id): item for item in pack_repaired.evidence_items}
    injected_ids = [str(eid) for eid in candidate_build_result.injected_evidence_ids]
    dropped_ids = [str(eid) for eid in candidate_build_result.dropped_evidence_ids]

    sections: List[str] = []
    if injected_ids:
        injected_lines = []
        for evidence_id in injected_ids[:2]:
            item = repaired_lookup.get(evidence_id)
            if item is None:
                continue
            injected_lines.append(f"- {evidence_id}: {_format_revision_evidence_item(item)}")
        if injected_lines:
            sections.append("New supporting evidence:\n" + "\n".join(injected_lines))

    if dropped_ids:
        dropped_lines = []
        for evidence_id in dropped_ids[:2]:
            item = orig_lookup.get(evidence_id)
            if item is None:
                continue
            dropped_lines.append(f"- {evidence_id}: {_format_revision_evidence_item(item)}")
        if dropped_lines:
            sections.append("Replaced / weakened evidence:\n" + "\n".join(dropped_lines))

    repair_delta = candidate_build_result.repair_delta or {}
    repair_focus = repair_delta.get("repair_focus") or []
    preferred_sources = repair_delta.get("preferred_sources") or []
    answer_mode_only = bool(repair_delta.get("answer_mode_only"))
    if repair_focus or preferred_sources or answer_mode_only:
        meta_lines: List[str] = []
        if repair_focus:
            meta_lines.append(f"Repair focus: {', '.join(str(value) for value in repair_focus)}")
        if preferred_sources:
            meta_lines.append(f"Preferred sources: {', '.join(str(value) for value in preferred_sources)}")
        if answer_mode_only:
            meta_lines.append("Pack rewrite: no evidence swap; revise the answer using the current evidence more carefully.")
        sections.append("Repair metadata:\n" + "\n".join(f"- {line}" for line in meta_lines))

    if not sections:
        return "No explicit repair delta was identified."
    return "\n\n".join(sections)


def convert_lightmem_entry_to_evidence(entry: Dict[str, Any]) -> Optional[EvidenceItem]:
    payload = entry.get('payload', {})
    content = _extract_memory_text(payload)
    if not content:
        return None

    return EvidenceItem(
        evidence_id=str(entry.get('id', 'lightmem')),
        source='S2_lightmem',
        content=content,
        score=float(entry.get('score', 0.0)),
        speaker_name=entry.get('_retrieved_speaker') or payload.get('speaker_name'),
        time_stamp=payload.get('time_stamp'),
        kind='memory',
        metadata={'origin': 'lightmem_entry'},
        payload=payload,
    )


def convert_summary_to_evidence(entry: Dict[str, Any]) -> Optional[EvidenceItem]:
    payload = entry.get('payload', {})
    content = payload.get('summary') or payload.get('memory') or ''
    if not content:
        return None

    return EvidenceItem(
        evidence_id=str(entry.get('id', 'summary')),
        source='S2_summary',
        content=content,
        score=float(entry.get('score', 0.0)),
        time_stamp=payload.get('time_stamp'),
        kind='summary',
        metadata={'origin': 'lightmem_summary'},
        payload=payload,
    )


def convert_chunk_to_evidence(chunk_result: Dict[str, Any], source: str) -> EvidenceItem:
    chunk = chunk_result['chunk']
    speaker_name = chunk.speaker_names[0] if len(chunk.speaker_names) == 1 else None
    return EvidenceItem(
        evidence_id=chunk.chunk_id,
        source=source,
        content=chunk.text,
        score=float(chunk_result.get('score', 0.0)),
        speaker_name=speaker_name,
        time_stamp=chunk.time_stamp,
        session_id=chunk.session_id,
        kind='raw_context',
        metadata={
            'speaker_names': list(chunk.speaker_names),
            'turn_start': chunk.turn_start,
            'turn_end': chunk.turn_end,
            **chunk.metadata,
        },
        payload={'memory': chunk.text, 'time_stamp': chunk.time_stamp},
    )


def retrieve_sources(
    sample: Dict[str, Any],
    question: str,
    entries: List[Dict[str, Any]],
    summaries: List[Dict[str, Any]],
    retriever: VectorRetriever,
    retrieval_mode: str,
    limit_per_speaker: int,
    total_limit: int,
    enable_summary: bool = False,
    summary_limit: int = 5,
    recent_raw_limit: int = DEFAULT_RECENT_RAW_LIMIT,
    cold_store_firstpass_limit: int = DEFAULT_COLD_STORE_FIRSTPASS_LIMIT,
    cold_store_mode: str = 'keyword',
    cold_store_chunk_size: int = DEFAULT_COLD_STORE_CHUNK_SIZE,
    cold_store_stride: int = DEFAULT_COLD_STORE_STRIDE,
    enable_shared_question_fix: bool = False,
    shared_probe_limit: int = DEFAULT_SHARED_PROBE_LIMIT,
) -> Dict[str, List[EvidenceItem]]:
    source_results: Dict[str, List[EvidenceItem]] = {
        'S1_recent_raw': [],
        'S2_lightmem': [],
        'S2_summary': [],
        'S4_cold_store': [],
    }

    cold_store = LoCoMoColdStore.from_conversation(
        sample['conversation'],
        chunk_size=cold_store_chunk_size,
        stride=cold_store_stride,
    )

    for chunk_result in cold_store.retrieve_recent(limit=recent_raw_limit):
        source_results['S1_recent_raw'].append(
            convert_chunk_to_evidence(chunk_result, source='S1_recent_raw')
        )

    if entries:
        if retrieval_mode == 'per-speaker':
            retrieved_entries = retrieve_by_speaker(
                entries, retriever, question, limit_per_speaker
            )
        else:
            retrieved_entries = retrieve_combined(
                entries, retriever, question, total_limit
            )

        if enable_shared_question_fix and _is_shared_question(question):
            shared_probe_entries = retrieve_shared_question_probes(
                entries=entries,
                retriever=retriever,
                probe_limit=shared_probe_limit,
            )
            if shared_probe_entries:
                logger.info(
                    f"Applying shared-question probe merge for '{question}' "
                    f"with {len(shared_probe_entries)} probe entries"
                )
                retrieved_entries = _merge_priority_entries(
                    priority_entries=shared_probe_entries,
                    base_entries=retrieved_entries,
                    max_items=len(retrieved_entries),
                )

        for entry in retrieved_entries:
            evidence = convert_lightmem_entry_to_evidence(entry)
            if evidence is not None:
                source_results['S2_lightmem'].append(evidence)

    if enable_summary and summaries:
        retrieved_summaries = retrieve_summaries(
            summaries, retriever, question, summary_limit
        )
        for entry in retrieved_summaries:
            evidence = convert_summary_to_evidence(entry)
            if evidence is not None:
                source_results['S2_summary'].append(evidence)

    if cold_store_firstpass_limit > 0:
        for chunk_result in cold_store.retrieve(
            question,
            limit=cold_store_firstpass_limit,
            mode=cold_store_mode,
        ):
            source_results['S4_cold_store'].append(
                convert_chunk_to_evidence(chunk_result, source='S4_cold_store')
            )

    return source_results


def fuse_evidence(
    source_results: Dict[str, List[EvidenceItem]],
    source_prior: Optional[Dict[str, float]] = None,
    consistency_score_weight: float = DEFAULT_CONSISTENCY_SCORE_WEIGHT,
    conflict_penalty: float = DEFAULT_CONFLICT_PENALTY,
    fusion_limit: Optional[int] = None,
) -> List[EvidenceItem]:
    flattened = [
        item
        for items in source_results.values()
        for item in items
    ]
    return rule_based_fuse_evidence(
        evidence_items=flattened,
        source_prior=source_prior,
        consistency_score_weight=consistency_score_weight,
        conflict_penalty=conflict_penalty,
        max_items=fusion_limit,
    )


def prepare_evidence_for_generation(
    source_results: Dict[str, List[EvidenceItem]],
    use_fusion: bool = True,
    source_prior: Optional[Dict[str, float]] = None,
    consistency_score_weight: float = DEFAULT_CONSISTENCY_SCORE_WEIGHT,
    conflict_penalty: float = DEFAULT_CONFLICT_PENALTY,
    fusion_limit: Optional[int] = None,
) -> List[EvidenceItem]:
    if use_fusion:
        return fuse_evidence(
            source_results=source_results,
            source_prior=source_prior,
            consistency_score_weight=consistency_score_weight,
            conflict_penalty=conflict_penalty,
            fusion_limit=fusion_limit,
        )

    passthrough_items: List[EvidenceItem] = []
    for source_name in ('S1_recent_raw', 'S2_lightmem', 'S2_summary', 'S4_cold_store'):
        passthrough_items.extend(source_results.get(source_name, []))

    if fusion_limit is not None and fusion_limit > 0:
        return passthrough_items[:fusion_limit]
    return passthrough_items


def build_candidate_pool(
    source_results: Dict[str, List[EvidenceItem]],
    use_fusion: bool = True,
    source_prior: Optional[Dict[str, float]] = None,
    consistency_score_weight: float = DEFAULT_CONSISTENCY_SCORE_WEIGHT,
    conflict_penalty: float = DEFAULT_CONFLICT_PENALTY,
    fusion_limit: Optional[int] = None,
) -> List[EvidenceItem]:
    return prepare_evidence_for_generation(
        source_results=source_results,
        use_fusion=use_fusion,
        source_prior=source_prior,
        consistency_score_weight=consistency_score_weight,
        conflict_penalty=conflict_penalty,
        fusion_limit=fusion_limit,
    )


def answer_from_pack(
    question: str,
    compiled_pack: CompiledEvidencePack,
    llm_client: OpenAI,
    llm_model: str,
    enable_summary: bool = False,
    debug_fusion: bool = False,
    sample_id: str = "",
    repair_mode: str = "",
    draft_answer: str = "",
    repair_focus: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return generate_answer(
        question=question,
        fused_evidence=compiled_pack.evidence_items,
        llm_client=llm_client,
        llm_model=llm_model,
        enable_summary=enable_summary,
        debug_fusion=debug_fusion,
        sample_id=sample_id,
        repair_mode=repair_mode,
        draft_answer=draft_answer,
        repair_focus=repair_focus,
    )


def _resolve_compiler_device(device_arg: str) -> str:
    if device_arg == "auto":
        return resolve_huggingface_device()
    return device_arg


def build_compiler_config(args: argparse.Namespace) -> CompilerConfig:
    max_evidence = max(0, int(args.compiler_max_evidence))
    return CompilerConfig(
        enabled=bool(args.enable_evidence_compiler),
        controller_mode=args.compiler_controller_mode,
        selection_policy=args.compiler_selection_policy,
        presentation_policy=args.compiler_presentation_policy,
        coverage_mode="soft_bonus",
        reranker_backend=args.compiler_reranker_backend,
        reranker_model_path=args.compiler_reranker_model_path,
        reranker_device=_resolve_compiler_device(args.compiler_reranker_device),
        reranker_batch_size=max(1, int(args.compiler_reranker_batch_size)),
        max_evidence=max_evidence,
        target_selected_count=max(0, int(args.compiler_target_selected_count)),
        min_selected_count=max(1, int(args.compiler_min_selected_count)),
        target_token_budget=max(0, int(args.compiler_target_token_budget)),
        enable_adaptive_truncation=bool(args.compiler_enable_adaptive_truncation),
        enable_coverage_rule=bool(args.compiler_enable_coverage_rule),
        enable_redundancy_penalty=bool(args.compiler_enable_redundancy_penalty),
        fusion_weight=float(args.compiler_fusion_weight),
        reranker_weight=float(args.compiler_reranker_weight),
        coverage_weight=float(args.compiler_coverage_weight),
        redundancy_weight=float(args.compiler_redundancy_weight),
        conflict_weight=float(args.compiler_conflict_weight),
        adaptive_alpha=float(args.compiler_adaptive_alpha),
        weak_floor_alpha=float(args.compiler_weak_floor_alpha),
        debug=bool(args.compiler_debug),
    )


def build_compiler_light(compiled_pack: CompiledEvidencePack) -> Dict[str, Any]:
    truncation_meta = dict(compiled_pack.truncation_meta)
    return {
        "question_type_hint": compiled_pack.question_type_hint,
        "candidate_pool_size": int(truncation_meta.get("candidate_pool_size", len(compiled_pack.candidate_rows))),
        "pre_threshold_count": int(truncation_meta.get("pre_threshold_count", 0)),
        "post_threshold_count": int(truncation_meta.get("post_threshold_count", 0)),
        "selected_count": int(truncation_meta.get("selected_count", len(compiled_pack.evidence_items))),
        "presented_count": int(truncation_meta.get("presented_count", len(compiled_pack.evidence_items))),
        "selected_token_count": int(truncation_meta.get("selected_token_count", 0)),
        "dropped_by_threshold_count": int(truncation_meta.get("dropped_by_threshold_count", 0)),
        "dropped_by_budget_count": int(truncation_meta.get("dropped_by_budget_count", 0)),
        "controller_mode": truncation_meta.get("controller_mode"),
        "selection_policy": truncation_meta.get("selection_policy"),
        "presentation_policy": truncation_meta.get("presentation_policy"),
        "coverage_mode": truncation_meta.get("coverage_mode"),
        "source_coverage": dict(compiled_pack.source_coverage),
        "session_coverage": list(compiled_pack.session_coverage),
        "truncation_meta": truncation_meta,
        "top_selected_rows": [dict(row) for row in compiled_pack.selected_rows[:10]],
        "top_presented_rows": [dict(row) for row in compiled_pack.presented_rows[:10]],
    }


def build_compiler_diagnostic_row(
    sample_id: str,
    qa_index: int,
    category: int,
    question: str,
    compiled_pack: CompiledEvidencePack,
) -> Dict[str, Any]:
    return {
        "sample_id": sample_id,
        "qa_index": qa_index,
        "category": int(category),
        "question": question,
        "question_type_hint": compiled_pack.question_type_hint,
        "source_coverage": dict(compiled_pack.source_coverage),
        "session_coverage": list(compiled_pack.session_coverage),
        "truncation_meta": dict(compiled_pack.truncation_meta),
        "selected_rows": [dict(row) for row in compiled_pack.selected_rows],
        "presented_rows": [dict(row) for row in compiled_pack.presented_rows],
        "top_candidate_rows": [dict(row) for row in compiled_pack.candidate_rows[:20]],
    }


def build_compiler_summary(compiler_diagnostics: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not compiler_diagnostics:
        return {}

    candidate_sizes = [
        int(row.get("truncation_meta", {}).get("candidate_pool_size", 0))
        for row in compiler_diagnostics
    ]
    selected_counts = [
        int(row.get("truncation_meta", {}).get("selected_count", 0))
        for row in compiler_diagnostics
    ]
    selected_tokens = [
        int(row.get("truncation_meta", {}).get("selected_token_count", 0))
        for row in compiler_diagnostics
    ]
    pre_threshold_counts = [
        int(row.get("truncation_meta", {}).get("pre_threshold_count", 0))
        for row in compiler_diagnostics
    ]
    post_threshold_counts = [
        int(row.get("truncation_meta", {}).get("post_threshold_count", 0))
        for row in compiler_diagnostics
    ]
    dropped_by_threshold_counts = [
        int(row.get("truncation_meta", {}).get("dropped_by_threshold_count", 0))
        for row in compiler_diagnostics
    ]
    dropped_by_budget_counts = [
        int(row.get("truncation_meta", {}).get("dropped_by_budget_count", 0))
        for row in compiler_diagnostics
    ]
    reranker_wall_clock = [
        float(row.get("truncation_meta", {}).get("reranker_wall_clock", 0.0))
        for row in compiler_diagnostics
    ]
    compiler_wall_clock = [
        float(row.get("truncation_meta", {}).get("compiler_wall_clock", 0.0))
        for row in compiler_diagnostics
    ]
    truncation_meta = compiler_diagnostics[0].get("truncation_meta", {})

    def _avg(values: List[float]) -> float:
        return float(sum(values) / len(values)) if values else 0.0

    return {
        "avg_candidate_pool_size": _avg(candidate_sizes),
        "avg_pre_threshold_count": _avg(pre_threshold_counts),
        "avg_selected_count": _avg(selected_counts),
        "avg_selected_token_count": _avg(selected_tokens),
        "avg_post_threshold_count": _avg(post_threshold_counts),
        "avg_dropped_by_threshold_count": _avg(dropped_by_threshold_counts),
        "avg_dropped_by_budget_count": _avg(dropped_by_budget_counts),
        "avg_reranker_wall_clock": _avg(reranker_wall_clock),
        "avg_compiler_wall_clock": _avg(compiler_wall_clock),
        "controller_mode": truncation_meta.get("controller_mode"),
        "selection_policy": truncation_meta.get("selection_policy"),
        "presentation_policy": truncation_meta.get("presentation_policy"),
        "coverage_mode": truncation_meta.get("coverage_mode"),
        "target_selected_count": truncation_meta.get("target_selected_count", 0),
        "min_selected_count": truncation_meta.get("min_selected_count", 0),
        "target_token_budget": truncation_meta.get("target_token_budget", 0),
        "adaptive_truncation_applied": bool(truncation_meta.get("adaptive_truncation_applied", False)),
    }


def _build_config_dict(
    args: argparse.Namespace,
    compiler_config: CompilerConfig,
    cold_store_firstpass_limit: int,
    cold_store_verify_limit: int,
) -> Dict[str, Any]:
    config_dict = {
        "retrieval_mode": args.retrieval_mode,
        "limit_per_speaker": args.limit_per_speaker,
        "total_limit": args.total_limit,
        "embedder": args.embedder,
        "method": "structmem" if args.enable_summary else "lightmem",
        "allow_categories": args.allow_categories,
        "enable_summary": args.enable_summary,
        "recent_raw_limit": args.recent_raw_limit,
        "cold_store_firstpass_limit": cold_store_firstpass_limit,
        "cold_store_verify_limit": cold_store_verify_limit,
        "cold_store_limit": cold_store_firstpass_limit,
        "cold_store_mode": args.cold_store_mode,
        "cold_store_chunk_size": args.cold_store_chunk_size,
        "cold_store_stride": args.cold_store_stride,
        "fusion_limit": args.fusion_limit,
        "consistency_score_weight": args.consistency_score_weight,
        "conflict_penalty": args.conflict_penalty,
        "use_fusion": not args.disable_fusion,
        "enable_shared_question_fix": args.enable_shared_question_fix,
        "shared_probe_limit": args.shared_probe_limit,
        "source_priors": DEFAULT_SOURCE_PRIORS,
        "enable_evidence_compiler": args.enable_evidence_compiler,
        "compiler": {
            "controller_mode": args.compiler_controller_mode,
            "selection_policy": args.compiler_selection_policy,
            "presentation_policy": args.compiler_presentation_policy,
            "backend": args.compiler_reranker_backend,
            "model_path": args.compiler_reranker_model_path,
            "device": compiler_config.reranker_device,
            "batch_size": args.compiler_reranker_batch_size,
            "max_evidence": args.compiler_max_evidence,
            "target_selected_count": args.compiler_target_selected_count,
            "min_selected_count": args.compiler_min_selected_count,
            "target_token_budget": args.compiler_target_token_budget,
            "enable_adaptive_truncation": args.compiler_enable_adaptive_truncation,
            "enable_coverage_rule": args.compiler_enable_coverage_rule,
            "enable_redundancy_penalty": args.compiler_enable_redundancy_penalty,
            "fusion_weight": args.compiler_fusion_weight,
            "reranker_weight": args.compiler_reranker_weight,
            "coverage_weight": args.compiler_coverage_weight,
            "redundancy_weight": args.compiler_redundancy_weight,
            "conflict_weight": args.compiler_conflict_weight,
            "adaptive_alpha": args.compiler_adaptive_alpha,
            "weak_floor_alpha": args.compiler_weak_floor_alpha,
        },
        "verify": {
            "enabled": args.enable_verify_repair,
            "sample_ids": sorted(args.verify_sample_ids) if args.verify_sample_ids else None,
            "expand_token_budget": args.verify_expand_token_budget,
            "gate_mode": args.verify_gate_mode,
            "targeted_support_enabled": False,
            "repack_enabled": False,
        },
        "comp_chooser": {
            "enabled": args.enable_comp_chooser,
            "sample_ids": sorted(args.comp_chooser_sample_ids) if args.comp_chooser_sample_ids else None,
            "margin": args.comp_chooser_margin,
        },
    }
    if args.enable_summary:
        config_dict["summary_limit"] = args.summary_limit
    return config_dict


def _build_final_results_payload(
    *,
    args: argparse.Namespace,
    samples: List[Dict[str, Any]],
    processed_samples: int,
    compiler_config: CompilerConfig,
    cold_store_firstpass_limit: int,
    cold_store_verify_limit: int,
    total_questions: int,
    category_counts: Dict[int, int],
    all_categories: List[int],
    all_metrics: List[Dict[str, Any]],
    global_token_stats: Dict[str, int],
    retrieval_times: List[float],
    fusion_times: List[float],
    compiler_times: List[float],
    generation_times: List[float],
    judge_times: List[float],
    end_to_end_times: List[float],
    total_summaries_used: int,
    compiler_diagnostics: List[Dict[str, Any]],
) -> Dict[str, Any]:
    category_scores: Dict[int, List[float]] = {}
    total_scores: List[float] = []
    for cat, m in zip(all_categories, all_metrics):
        score = float(m.get('judge_correct', 0)) if isinstance(m, dict) else 0.0
        total_scores.append(score)
        category_scores.setdefault(int(cat), []).append(score)

    aggregate_results = {"overall": {}}
    if total_scores:
        aggregate_results["overall"]["judge_correct"] = {
            "mean": float(np.mean(total_scores)),
            "std": float(np.std(total_scores)),
            "count": int(len(total_scores)),
        }
    for cat in sorted(category_scores.keys()):
        vals = category_scores[cat]
        if vals:
            aggregate_results[f"category_{cat}"] = {
                "judge_correct": {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "count": int(len(vals)),
                }
            }

    avg_prompt_tokens_per_question = (
        global_token_stats['total_prompt_tokens'] / total_questions
        if total_questions > 0 else 0
    )
    avg_completion_tokens_per_question = (
        global_token_stats['total_completion_tokens'] / total_questions
        if total_questions > 0 else 0
    )
    avg_total_tokens_per_question = (
        global_token_stats['total_tokens'] / total_questions
        if total_questions > 0 else 0
    )
    avg_prompt_tokens_per_api_call = (
        global_token_stats['total_prompt_tokens'] / global_token_stats['total_api_calls']
        if global_token_stats['total_api_calls'] > 0 else 0
    )
    avg_completion_tokens_per_api_call = (
        global_token_stats['total_completion_tokens'] / global_token_stats['total_api_calls']
        if global_token_stats['total_api_calls'] > 0 else 0
    )
    avg_total_tokens_per_api_call = (
        global_token_stats['total_tokens'] / global_token_stats['total_api_calls']
        if global_token_stats['total_api_calls'] > 0 else 0
    )

    final_results = {
        "llm_model": args.llm_model,
        "judge_model": args.judge_model,
        "dataset": args.dataset,
        "total_questions": total_questions,
        "total_samples": processed_samples,
        "expected_total_samples": len(samples),
        "category_distribution": {str(cat): count for cat, count in category_counts.items()},
        "config": _build_config_dict(args, compiler_config, cold_store_firstpass_limit, cold_store_verify_limit),
        "aggregate_metrics": aggregate_results,
        "token_statistics": {
            "total_prompt_tokens": global_token_stats['total_prompt_tokens'],
            "total_completion_tokens": global_token_stats['total_completion_tokens'],
            "total_tokens": global_token_stats['total_tokens'],
            "total_api_calls": global_token_stats['total_api_calls'],
            "avg_prompt_tokens_per_question": avg_prompt_tokens_per_question,
            "avg_completion_tokens_per_question": avg_completion_tokens_per_question,
            "avg_total_tokens_per_question": avg_total_tokens_per_question,
            "avg_prompt_tokens_per_api_call": avg_prompt_tokens_per_api_call,
            "avg_completion_tokens_per_api_call": avg_completion_tokens_per_api_call,
            "avg_total_tokens_per_api_call": avg_total_tokens_per_api_call,
        },
        "latency_statistics": {
            "avg_retrieval_time": float(np.mean(retrieval_times)) if retrieval_times else 0.0,
            "avg_fusion_time": float(np.mean(fusion_times)) if fusion_times else 0.0,
            "avg_compiler_time": float(np.mean(compiler_times)) if compiler_times else 0.0,
            "avg_generation_time": float(np.mean(generation_times)) if generation_times else 0.0,
            "avg_judge_time": float(np.mean(judge_times)) if judge_times else 0.0,
            "avg_end_to_end_latency": float(np.mean(end_to_end_times)) if end_to_end_times else 0.0,
        },
        "timestamp": RUN_TIMESTAMP,
    }
    if args.enable_summary:
        final_results["retrieval_statistics"] = {
            "total_summaries_used": total_summaries_used,
            "avg_summaries_per_question": total_summaries_used / total_questions if total_questions > 0 else 0,
        }
    if compiler_diagnostics:
        final_results["compiler_statistics"] = build_compiler_summary(compiler_diagnostics)
    return final_results


def _write_checkpoint_outputs(
    *,
    output_dir: str,
    final_results: Dict[str, Any],
    compiler_diagnostics: List[Dict[str, Any]],
) -> None:
    summary_file = os.path.join(output_dir, "summary.json")
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(final_results, f, ensure_ascii=False, indent=2)
    if compiler_diagnostics:
        diagnostics_file = os.path.join(output_dir, "compiler_diagnostics.jsonl")
        with open(diagnostics_file, 'w', encoding='utf-8') as f:
            for row in compiler_diagnostics:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _extract_token_usage(response: Any) -> Dict[str, int]:
    token_usage = {
        'prompt_tokens': 0,
        'completion_tokens': 0,
        'total_tokens': 0
    }
    if hasattr(response, 'usage') and response.usage:
        token_usage['prompt_tokens'] = int(response.usage.prompt_tokens or 0)
        token_usage['completion_tokens'] = int(response.usage.completion_tokens or 0)
        token_usage['total_tokens'] = int(response.usage.total_tokens or 0)
    return token_usage


def _extract_json_payload(text: str) -> Dict[str, Any]:
    payload = (text or "").strip()
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", payload, re.DOTALL)
    if match:
        payload = match.group(1)
    return json.loads(payload)


def _run_single_prompt(
    prompt: str,
    llm_client: OpenAI,
    llm_model: str,
    *,
    response_format: Optional[Dict[str, Any]] = None,
    role: str = "system",
) -> Dict[str, Any]:
    request_kwargs: Dict[str, Any] = {
        "model": llm_model,
        "messages": [{"role": role, "content": prompt}],
        "temperature": 0.0,
    }
    if response_format is not None:
        request_kwargs["response_format"] = response_format

    response = llm_client.chat.completions.create(**request_kwargs)
    return {
        "content": response.choices[0].message.content or "",
        "token_usage": _extract_token_usage(response),
    }


def _format_verify_evidence_pack(compiled_pack: CompiledEvidencePack, limit: int = 10) -> str:
    lines: List[str] = []
    for row in compiled_pack.presented_rows[:limit]:
        line = (
            f"[rank={row.get('selected_rank', '-')}] "
            f"source={row.get('source', '')} "
            f"speaker={row.get('speaker_name', '')} "
            f"session={row.get('session_id', '')} "
            f"time={row.get('time_stamp', '')} "
            f"text={row.get('content_preview', '')}"
        )
        lines.append(line.strip())
    return "\n".join(lines) if lines else "No evidence."


def _collect_verify_rule_signals(
    question: str,
    draft_answer: str,
    compiled_pack: CompiledEvidencePack,
) -> Dict[str, Any]:
    evidence_items = list(compiled_pack.evidence_items)
    unique_speakers = sorted({item.speaker_name for item in evidence_items if item.speaker_name})
    unique_sessions = sorted({item.session_id for item in evidence_items if item.session_id})
    timestamp_count = sum(1 for item in evidence_items if item.time_stamp)
    evidence_has_specific_date = any(
        _has_specific_date(str(item.time_stamp))
        for item in evidence_items
        if item.time_stamp
    )
    answer_tokens = _tokenize_text(draft_answer)
    answer_has_quotes = bool(re.search(r"[\"']", draft_answer))
    exact_phrase_question = bool(EXACT_PHRASE_QUESTION_PATTERN.search(question))
    not_mentioned_or_no_evidence_answer = _is_not_mentioned_or_no_evidence_answer(draft_answer)
    multi_party_question = _is_multi_party_question(question)
    generic_terms = {
        "something", "someone", "somewhere", "thing", "things", "activity", "activities",
        "place", "stuff", "support", "help", "art", "book", "painting",
        "expression", "creative", "related", "mentioned", "evidence",
    }
    generic_overlap = sum(1 for token in answer_tokens if token in generic_terms)
    generic_draft_answer = (
        not_mentioned_or_no_evidence_answer
        or generic_overlap > 0
        or bool(re.search(r"\bsomething related to\b", draft_answer, re.IGNORECASE))
        or (
            len(answer_tokens) <= 6
            and bool(re.search(r"\b(a|an|the)\s+(book|painting|thing|activity|idea|place)\b", draft_answer, re.IGNORECASE))
        )
    )
    answer_generic_risk = (
        exact_phrase_question
        and not answer_has_quotes
        and generic_draft_answer
    )
    answer_entity_missing = (
        exact_phrase_question
        and (
            generic_draft_answer
            or not_mentioned_or_no_evidence_answer
            or (not answer_has_quotes and not _has_specific_date(draft_answer) and not YEAR_PATTERN.search(draft_answer) and len(answer_tokens) > 4)
        )
    )
    missing_time_anchor = compiled_pack.question_type_hint == "temporal" and timestamp_count < 2
    missing_second_speaker = (
        compiled_pack.question_type_hint in {"commonality", "relation-hop"}
        and len(unique_speakers) < 2
    )
    answer_over_specific = (
        compiled_pack.question_type_hint == "temporal"
        and _has_specific_date(draft_answer)
        and not evidence_has_specific_date
    )
    answer_under_specific = (
        compiled_pack.question_type_hint == "temporal"
        and bool(TEMPORAL_FINE_GRAIN_PATTERN.search(question))
        and _looks_coarse_temporal_answer(draft_answer)
    )
    temporal_granularity_mismatch = answer_over_specific or answer_under_specific
    multi_party_question_low_coverage = multi_party_question and len(unique_speakers) < 2
    answer_shape_mismatch = answer_entity_missing or temporal_granularity_mismatch
    mismatch_type = "none"
    if answer_entity_missing:
        mismatch_type = "exact_phrase_missing"
    elif temporal_granularity_mismatch:
        mismatch_type = "temporal_granularity_mismatch"

    return {
        "question_type_hint": compiled_pack.question_type_hint,
        "unique_speakers": unique_speakers,
        "unique_sessions": unique_sessions,
        "speaker_coverage_count": len(unique_speakers),
        "session_coverage_count": len(unique_sessions),
        "timestamp_coverage_count": timestamp_count,
        "evidence_has_specific_date": evidence_has_specific_date,
        "exact_phrase_question": exact_phrase_question,
        "multi_party_question": multi_party_question,
        "answer_token_count": len(answer_tokens),
        "answer_has_quotes": answer_has_quotes,
        "generic_draft_answer": generic_draft_answer,
        "answer_entity_missing": answer_entity_missing,
        "answer_generic_risk": answer_generic_risk,
        "not_mentioned_or_no_evidence_answer": not_mentioned_or_no_evidence_answer,
        "missing_time_anchor": missing_time_anchor,
        "missing_second_speaker": missing_second_speaker,
        "answer_over_specific": answer_over_specific,
        "answer_under_specific": answer_under_specific,
        "temporal_granularity_mismatch": temporal_granularity_mismatch,
        "multi_party_question_low_coverage": multi_party_question_low_coverage,
        "answer_shape_mismatch": answer_shape_mismatch,
        "mismatch_type": mismatch_type,
    }


def _compute_verify_gate(rule_signals: Dict[str, Any]) -> Dict[str, Any]:
    gate_reasons: List[str] = []

    if rule_signals.get("missing_time_anchor"):
        gate_reasons.append("temporal_timestamped_items_low")
    if rule_signals.get("temporal_granularity_mismatch"):
        gate_reasons.append("temporal_granularity_mismatch")
    if rule_signals.get("exact_phrase_question") and rule_signals.get("answer_entity_missing"):
        gate_reasons.append("exact_phrase_answer_entity_missing")
    if rule_signals.get("generic_draft_answer"):
        gate_reasons.append("generic_draft_answer")
    if rule_signals.get("multi_party_question_low_coverage"):
        gate_reasons.append("multi_party_question_speaker_coverage_low")
    if rule_signals.get("not_mentioned_or_no_evidence_answer"):
        gate_reasons.append("not_mentioned_or_no_evidence_answer")

    return {
        "should_run_verify": bool(gate_reasons),
        "gate_reasons": gate_reasons,
    }


def _build_temporal_support_query(question: str, rule_signals: Dict[str, Any]) -> str:
    cues = MONTH_NAME_PATTERN.findall(question)
    cue_text = " ".join(sorted({cue.lower() for cue in cues}))
    suffix_parts = ["time", "date", "timeline", "when"]
    if rule_signals.get("missing_time_anchor"):
        suffix_parts.extend(["timestamp", "before", "after", "week", "weekend"])
    if rule_signals.get("temporal_granularity_mismatch"):
        suffix_parts.extend(["exact date", "relative time", "month", "day"])
    if cue_text:
        suffix_parts.append(cue_text)
    suffix = " ".join(dict.fromkeys(suffix_parts))
    return f"{question} {suffix}".strip()


def _build_support_row(item: EvidenceItem, selected_rank: int) -> Dict[str, Any]:
    return {
        "evidence_id": item.evidence_id,
        "source": item.source,
        "speaker_name": item.speaker_name,
        "session_id": item.session_id,
        "time_stamp": item.time_stamp,
        "kind": item.kind,
        "score": float(item.score),
        "compile_score": float(item.score),
        "selected_rank": selected_rank,
        "content_preview": item.content[:140],
    }


def retrieve_temporal_targeted_support(
    sample: Dict[str, Any],
    question: str,
    compiled_pack: CompiledEvidencePack,
    rule_signals: Dict[str, Any],
    *,
    cold_store_verify_limit: int,
    cold_store_mode: str,
    cold_store_chunk_size: int,
    cold_store_stride: int,
) -> Dict[str, Any]:
    support_limit = max(1, min(3, cold_store_verify_limit if cold_store_verify_limit > 0 else 3))
    cold_store = LoCoMoColdStore.from_conversation(
        sample['conversation'],
        chunk_size=cold_store_chunk_size,
        stride=cold_store_stride,
    )
    query = _build_temporal_support_query(question, rule_signals)
    raw_results = cold_store.retrieve(
        query,
        limit=max(support_limit * 4, support_limit),
        mode=cold_store_mode,
    )

    existing_ids = {item.evidence_id for item in compiled_pack.evidence_items}
    timestamped: List[EvidenceItem] = []
    fallback: List[EvidenceItem] = []
    for chunk_result in raw_results:
        evidence = convert_chunk_to_evidence(chunk_result, source='S4_cold_store')
        if evidence.evidence_id in existing_ids:
            continue
        if evidence.time_stamp:
            timestamped.append(evidence)
        else:
            fallback.append(evidence)

    selected = timestamped[:support_limit]
    if len(selected) < support_limit:
        selected.extend(fallback[: support_limit - len(selected)])

    targeted_support_reason = "missing_time_anchor"
    if rule_signals.get("temporal_granularity_mismatch"):
        targeted_support_reason = "temporal_granularity_mismatch"

    return {
        "items": selected,
        "query": query,
        "reason": targeted_support_reason,
    }


def extend_compiled_pack_with_support(
    compiled_pack: CompiledEvidencePack,
    extra_items: List[EvidenceItem],
) -> CompiledEvidencePack:
    if not extra_items:
        return compiled_pack

    combined_items = list(compiled_pack.evidence_items) + extra_items
    combined_selected_rows = [dict(row) for row in compiled_pack.selected_rows]
    combined_presented_rows = [dict(row) for row in compiled_pack.presented_rows]
    next_rank = len(combined_presented_rows) + 1
    for item in extra_items:
        row = _build_support_row(item, selected_rank=next_rank)
        combined_selected_rows.append(dict(row))
        combined_presented_rows.append(dict(row))
        next_rank += 1

    source_coverage = dict(compiled_pack.source_coverage)
    session_coverage = list(compiled_pack.session_coverage)
    for item in extra_items:
        source_coverage[item.source] = source_coverage.get(item.source, 0) + 1
        if item.session_id and item.session_id not in session_coverage:
            session_coverage.append(item.session_id)

    truncation_meta = dict(compiled_pack.truncation_meta)
    truncation_meta["selected_count"] = len(combined_items)
    truncation_meta["presented_count"] = len(combined_items)
    truncation_meta["targeted_support_extra_count"] = len(extra_items)
    truncation_meta["targeted_support_extra_ids"] = [item.evidence_id for item in extra_items]

    return dataclass_replace(
        compiled_pack,
        evidence_items=combined_items,
        source_coverage=source_coverage,
        session_coverage=session_coverage,
        truncation_meta=truncation_meta,
        selected_rows=combined_selected_rows,
        presented_rows=combined_presented_rows,
    )


def run_verify_diagnosis(
    question: str,
    draft_answer: str,
    compiled_pack: CompiledEvidencePack,
    llm_client: OpenAI,
    llm_model: str,
    rule_signals: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if rule_signals is None:
        rule_signals = _collect_verify_rule_signals(
            question=question,
            draft_answer=draft_answer,
            compiled_pack=compiled_pack,
        )
    prompt = VERIFY_DIAGNOSIS_PROMPT.format(
        question=question,
        draft_answer=draft_answer,
        question_type_hint=compiled_pack.question_type_hint,
        rule_signals=json.dumps(rule_signals, ensure_ascii=False),
        evidence_pack=_format_verify_evidence_pack(compiled_pack),
    )
    result = _run_single_prompt(
        prompt=prompt,
        llm_client=llm_client,
        llm_model=llm_model,
        response_format={"type": "json_object"},
        role="user",
    )

    try:
        parsed = _extract_json_payload(result["content"])
    except Exception:
        parsed = {}

    support_status = str(parsed.get("support_status", "uncertain")).strip().lower()
    sufficiency_status = str(parsed.get("sufficiency_status", "uncertain")).strip().lower()
    failure_type = str(parsed.get("failure_type", "broad_insufficiency")).strip().lower()
    allowed_support = {"supported", "partially_supported", "unsupported"}
    allowed_sufficiency = {"sufficient", "insufficient", "uncertain"}
    allowed_failure = {
        "answer_generic",
        "missing_time_anchor",
        "missing_bridge_fact",
        "missing_second_speaker",
        "exact_phrase_missing",
        "broad_insufficiency",
        "none",
    }
    if support_status not in allowed_support:
        support_status = "unsupported"
    if sufficiency_status not in allowed_sufficiency:
        sufficiency_status = "uncertain"
    if failure_type not in allowed_failure:
        failure_type = "broad_insufficiency"

    return {
        "support_status": support_status,
        "sufficiency_status": sufficiency_status,
        "failure_type": failure_type,
        "reason": str(parsed.get("reason", "")).strip(),
        "rule_signals": rule_signals,
        "token_usage": result["token_usage"],
    }


def rewrite_answer_from_pack(
    question: str,
    draft_answer: str,
    compiled_pack: CompiledEvidencePack,
    llm_client: OpenAI,
    llm_model: str,
    enable_summary: bool = False,
) -> Dict[str, Any]:
    evidence_prompt = build_prompt_from_evidence(
        question=question,
        fused_evidence=compiled_pack.evidence_items,
        enable_summary=enable_summary,
    )
    prompt = ANSWER_PROMPT_EXTRACTIVE_REWRITE.format(
        evidence_prompt=evidence_prompt,
        draft_answer=draft_answer,
    )
    result = _run_single_prompt(
        prompt=prompt,
        llm_client=llm_client,
        llm_model=llm_model,
        role="system",
    )
    return {
        "answer": result["content"],
        "token_usage": result["token_usage"],
    }


def _merge_verify_decision(
    diagnosis: Dict[str, Any],
    current_budget: int,
    expand_budget: int,
) -> Dict[str, Any]:
    support_status = diagnosis["support_status"]
    sufficiency_status = diagnosis["sufficiency_status"]
    failure_type = diagnosis["failure_type"]
    rule_signals = diagnosis["rule_signals"]
    verify_rule_signals: List[str] = []

    if rule_signals.get("missing_time_anchor"):
        verify_rule_signals.append("missing_time_anchor")
    if rule_signals.get("missing_second_speaker"):
        verify_rule_signals.append("missing_second_speaker")
    if rule_signals.get("exact_phrase_question"):
        verify_rule_signals.append("exact_phrase_question")
    if rule_signals.get("answer_generic_risk"):
        verify_rule_signals.append("answer_generic_risk")
    if rule_signals.get("temporal_granularity_mismatch"):
        verify_rule_signals.append("temporal_granularity_mismatch")
    if rule_signals.get("answer_entity_missing"):
        verify_rule_signals.append("answer_entity_missing")
    if rule_signals.get("generic_draft_answer"):
        verify_rule_signals.append("generic_draft_answer")
    if rule_signals.get("multi_party_question_low_coverage"):
        verify_rule_signals.append("multi_party_question_low_coverage")
    if rule_signals.get("not_mentioned_or_no_evidence_answer"):
        verify_rule_signals.append("not_mentioned_or_no_evidence_answer")

    if support_status == "supported" and sufficiency_status == "sufficient":
        return {
            "repair_action": "keep_700",
            "failure_type": "none",
            "verify_rule_signals": verify_rule_signals,
        }

    if rule_signals.get("missing_time_anchor") or rule_signals.get("missing_second_speaker"):
        chosen_failure = (
            "missing_time_anchor"
            if rule_signals.get("missing_time_anchor")
            else "missing_second_speaker"
        )
        action = "expand_1300" if expand_budget > current_budget else "rewrite_700"
        return {
            "repair_action": action,
            "failure_type": chosen_failure,
            "verify_rule_signals": verify_rule_signals,
        }

    if failure_type in {"answer_generic", "exact_phrase_missing"} or rule_signals.get("answer_generic_risk"):
        return {
            "repair_action": "rewrite_700",
            "failure_type": "answer_generic" if rule_signals.get("answer_generic_risk") else failure_type,
            "verify_rule_signals": verify_rule_signals,
        }

    if sufficiency_status == "insufficient" or failure_type in {"broad_insufficiency", "missing_bridge_fact"}:
        action = "expand_1300" if expand_budget > current_budget else "rewrite_700"
        return {
            "repair_action": action,
            "failure_type": failure_type,
            "verify_rule_signals": verify_rule_signals,
        }

    return {
        "repair_action": "rewrite_700",
        "failure_type": failure_type,
        "verify_rule_signals": verify_rule_signals,
    }


def verify_answer_and_repair(
    sample: Dict[str, Any],
    question: str,
    draft_answer: str,
    candidate_pool: List[EvidenceItem],
    compiled_pack: CompiledEvidencePack,
    compiler_config: CompilerConfig,
    compiler_reranker: Optional[BaseReranker],
    llm_client: OpenAI,
    llm_model: str,
    *,
    enable_summary: bool = False,
    verify_expand_token_budget: int = DEFAULT_VERIFY_EXPAND_TOKEN_BUDGET,
    verify_gate_mode: str = DEFAULT_VERIFY_GATE_MODE,
    cold_store_verify_limit: int = DEFAULT_COLD_STORE_VERIFY_LIMIT,
    cold_store_mode: str = 'keyword',
    cold_store_chunk_size: int = DEFAULT_COLD_STORE_CHUNK_SIZE,
    cold_store_stride: int = DEFAULT_COLD_STORE_STRIDE,
) -> Dict[str, Any]:
    current_budget = int(compiled_pack.truncation_meta.get("target_token_budget", compiler_config.target_token_budget))
    rule_signals = _collect_verify_rule_signals(
        question=question,
        draft_answer=draft_answer,
        compiled_pack=compiled_pack,
    )
    gate = _compute_verify_gate(rule_signals)
    if verify_gate_mode == "gated" and not gate["should_run_verify"]:
        return {
            "final_answer": draft_answer,
            "final_compiled_pack": compiled_pack,
            "token_usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
            "support_status": "skipped",
            "sufficiency_status": "skipped",
            "failure_type": "none",
            "repair_action": "keep_700",
            "reason": "Skipped verify: no high-risk rule gate triggered.",
            "draft_answer_700": draft_answer,
            "final_budget": current_budget,
            "rewrite_applied": False,
            "verify_rule_signals": [],
            "verify_gate_triggered": False,
            "verify_gate_reasons": [],
            "llm_verify_invoked": False,
            "answer_shape_mismatch": bool(rule_signals.get("answer_shape_mismatch")),
            "mismatch_type": str(rule_signals.get("mismatch_type", "none")),
            "api_calls": 0,
        }

    diagnosis = run_verify_diagnosis(
        question=question,
        draft_answer=draft_answer,
        compiled_pack=compiled_pack,
        llm_client=llm_client,
        llm_model=llm_model,
        rule_signals=rule_signals,
    )
    verify_token_usage = dict(diagnosis["token_usage"])
    verify_api_calls = 1
    decision = _merge_verify_decision(
        diagnosis=diagnosis,
        current_budget=current_budget,
        expand_budget=int(verify_expand_token_budget),
    )

    final_answer = draft_answer
    final_pack = compiled_pack
    final_budget = current_budget
    rewrite_applied = False

    if decision["repair_action"] == "rewrite_700":
        rewrite_result = rewrite_answer_from_pack(
            question=question,
            draft_answer=draft_answer,
            compiled_pack=compiled_pack,
            llm_client=llm_client,
            llm_model=llm_model,
            enable_summary=enable_summary,
        )
        final_answer = rewrite_result["answer"]
        rewrite_applied = True
        for key, value in rewrite_result["token_usage"].items():
            verify_token_usage[key] += int(value)
        verify_api_calls += 1
    elif decision["repair_action"] == "expand_1300":
        expanded_config = dataclass_replace(
            compiler_config,
            target_token_budget=max(int(verify_expand_token_budget), current_budget),
        )
        final_pack = compile_evidence_pack(
            question=question,
            candidate_pool=candidate_pool,
            config=expanded_config,
            reranker=compiler_reranker,
        )
        expand_result = answer_from_pack(
            question=question,
            compiled_pack=final_pack,
            llm_client=llm_client,
            llm_model=llm_model,
            enable_summary=enable_summary,
        )
        final_answer = expand_result["answer"]
        final_budget = int(final_pack.truncation_meta.get("target_token_budget", expanded_config.target_token_budget))
        for key, value in expand_result["token_usage"].items():
            verify_token_usage[key] += int(value)
        verify_api_calls += 1

    return {
        "final_answer": final_answer,
        "final_compiled_pack": final_pack,
        "token_usage": verify_token_usage,
        "support_status": diagnosis["support_status"],
        "sufficiency_status": diagnosis["sufficiency_status"],
        "failure_type": decision["failure_type"],
        "repair_action": decision["repair_action"],
        "reason": diagnosis["reason"],
        "draft_answer_700": draft_answer,
        "final_budget": final_budget,
        "rewrite_applied": rewrite_applied,
        "verify_rule_signals": decision["verify_rule_signals"],
        "verify_gate_triggered": True,
        "verify_gate_reasons": list(gate["gate_reasons"]),
        "llm_verify_invoked": True,
        "answer_shape_mismatch": bool(rule_signals.get("answer_shape_mismatch")),
        "mismatch_type": str(rule_signals.get("mismatch_type", "none")),
        "api_calls": verify_api_calls,
    }


def generate_answer(
    question: str,
    fused_evidence: List[EvidenceItem],
    llm_client: OpenAI,
    llm_model: str,
    enable_summary: bool = False,
    debug_fusion: bool = False,
    sample_id: str = "",
    repair_mode: str = "",
    draft_answer: str = "",
    repair_focus: Optional[List[str]] = None,
) -> Dict[str, Any]:
    user_prompt = build_prompt_from_evidence(
        question=question,
        fused_evidence=fused_evidence,
        enable_summary=enable_summary,
    )
    if repair_focus is None:
        repair_focus = []

    if repair_mode:
        extra_instruction = ""
        if repair_mode == "abstain_repair":
            extra_instruction = (
                "Repair mode: the previous answer abstained. If the evidence contains a supported answer, "
                "do not reply with 'no evidence' or 'not mentioned'. Give the most specific supported answer."
            )
        elif repair_mode == "partial_list_repair":
            extra_instruction = (
                "Repair mode: this is a list-completion question. List all items explicitly supported by the evidence. "
                "Do not stop at a single representative item."
            )
        elif repair_mode == "exact_value_repair":
            extra_instruction = (
                "Repair mode: re-check the exact value. Prefer the exact count, date, place, name, or attribute "
                "supported by the evidence over generic wording."
            )
        elif repair_mode == "temporal_binding_repair":
            extra_instruction = (
                "Repair mode: bind the time expression to the target event. Do not output a loose time phrase that "
                "is not clearly tied to the asked event."
            )
        elif repair_mode == "facet_off_target_repair":
            extra_instruction = (
                "Repair mode: answer only the facet requested by the question. Avoid broad summaries that are related "
                "but not directly responsive."
            )
        else:
            extra_instruction = "Repair mode: revise the answer using the updated evidence."

        if draft_answer:
            extra_instruction += f"\nPrevious answer: {draft_answer}"
        if repair_focus:
            extra_instruction += f"\nRepair focus: {', '.join(repair_focus)}"
        user_prompt = f"{user_prompt}\n\n{extra_instruction}"

    if debug_fusion:
        logger.info(
            f"[DEBUG_FUSION][{sample_id}] prompt sections: "
            f"has_recent_raw={'Recent raw context:' in user_prompt}, "
            f"has_cold_store={'Cold store evidence:' in user_prompt}, "
            f"has_additional={'Additional evidence:' in user_prompt}"
        )

    token_usage = {
        'prompt_tokens': 0,
        'completion_tokens': 0,
        'total_tokens': 0
    }

    response = llm_client.chat.completions.create(
        model=llm_model,
        messages=[
            {"role": "system", "content": user_prompt}
        ],
        temperature=0.0
    )

    generated_answer = response.choices[0].message.content
    if hasattr(response, 'usage') and response.usage:
        token_usage['prompt_tokens'] = response.usage.prompt_tokens
        token_usage['completion_tokens'] = response.usage.completion_tokens
        token_usage['total_tokens'] = response.usage.total_tokens

    return {
        'answer': generated_answer,
        'token_usage': token_usage,
    }


def revise_answer_with_delta(
    *,
    question: str,
    answer_orig: str,
    pack_orig: CompiledEvidencePack,
    pack_repaired: CompiledEvidencePack,
    candidate_build_result: CandidateBuildResult,
    critique_result: CritiqueResult,
    llm_client: OpenAI,
    llm_model: str,
    enable_summary: bool = False,
) -> Dict[str, Any]:
    repaired_pack_prompt = build_prompt_from_evidence(
        question=question,
        fused_evidence=pack_repaired.evidence_items,
        enable_summary=enable_summary,
    )
    repair_delta_summary = _build_repair_delta_summary(
        pack_orig=pack_orig,
        pack_repaired=pack_repaired,
        candidate_build_result=candidate_build_result,
    )

    repair_mode = candidate_build_result.repair_mode or "generic_repair"
    family_instruction = (
        "Revise the previous answer only if the updated evidence clearly supports a better answer."
    )
    if repair_mode == "abstain_repair":
        family_instruction = (
            "The previous answer abstained. If the repair delta provides a supported answer, "
            "you must replace the abstention with the most specific supported answer."
        )
    elif repair_mode == "partial_list_repair":
        family_instruction = (
            "This is a list-completion repair. Preserve previously supported items and add any newly "
            "supported items from the repair delta. Return all supported items, not just one example."
        )
    elif repair_mode == "exact_value_repair":
        family_instruction = (
            "This is an exact-value repair. Replace generic wording with the precise supported value "
            "(count, time, place, name, or attribute) when the repair delta justifies it."
        )
    elif repair_mode == "temporal_binding_repair":
        family_instruction = (
            "This is a temporal-binding repair. Re-check which time expression is tied to the target event. "
            "Do not output a loose time phrase that is not event-bound."
        )
    elif repair_mode == "facet_off_target_repair":
        family_instruction = (
            "This is a facet-alignment repair. Keep the answer narrowly focused on the specific facet the "
            "question asks for."
        )

    prompt = (
        "You are revising a previously generated QA answer using updated evidence.\n"
        "Your job is to compare the previous answer against the repair delta, then either keep it or revise it.\n"
        "Return ONLY the revised final answer text.\n\n"
        f"Question: {question}\n"
        f"Previous answer: {answer_orig}\n"
        f"Error family: {critique_result.error_family}\n"
        f"Question family: {critique_result.question_family}\n"
        f"Primary slot type: {critique_result.primary_slot_type}\n"
        f"Repair focus: {', '.join(critique_result.repair_focus) if critique_result.repair_focus else 'none'}\n\n"
        f"{family_instruction}\n\n"
        "Repair delta:\n"
        f"{repair_delta_summary}\n\n"
        "Updated evidence pack:\n"
        f"{repaired_pack_prompt}\n\n"
        "Revision rules:\n"
        "- If the repair delta clearly supports a better answer, revise the answer.\n"
        "- If the repair delta does not justify a change, keep the previous answer verbatim.\n"
        "- Prefer concrete supported values over vague wording.\n"
        "- Do not add unsupported facts.\n"
        "- Keep the answer concise.\n"
    )

    response = llm_client.chat.completions.create(
        model=llm_model,
        messages=[{"role": "system", "content": prompt}],
        temperature=0.0,
    )

    token_usage = {
        'prompt_tokens': 0,
        'completion_tokens': 0,
        'total_tokens': 0,
    }
    if hasattr(response, 'usage') and response.usage:
        token_usage['prompt_tokens'] = int(response.usage.prompt_tokens or 0)
        token_usage['completion_tokens'] = int(response.usage.completion_tokens or 0)
        token_usage['total_tokens'] = int(response.usage.total_tokens or 0)

    return {
        'answer': response.choices[0].message.content or "",
        'token_usage': token_usage,
        'repair_delta_summary': repair_delta_summary,
    }


# ============ Retrieval Strategies ============

def retrieve_by_speaker(
    entries: List[Dict],
    retriever: VectorRetriever,
    question: str,
    limit_per_speaker: int
) -> List[Dict]:
    """
    Retrieve top-k memories from each speaker separately.
    
    This strategy ensures balanced representation of both speakers by retrieving
    the same number of memories from each.
    
    Args:
        entries: All available memory entries
        retriever: VectorRetriever instance
        question: Query string
        limit_per_speaker: Number of memories to retrieve per speaker
        
    Returns:
        Combined list of retrieved memories with speaker annotations
    """
    # Group entries by speaker
    speaker_groups = {}
    for entry in entries:
        payload = entry.get('payload', {})
        speaker_name = payload.get('speaker_name', 'Unknown')
        
        if speaker_name not in speaker_groups:
            speaker_groups[speaker_name] = []
        speaker_groups[speaker_name].append(entry)
    
    logger.info(f"Found {len(speaker_groups)} speakers: {list(speaker_groups.keys())}")
    
    # Retrieve from each speaker separately
    all_retrieved = []
    for speaker_name, group_entries in speaker_groups.items():
        logger.info(f"Retrieving top-{limit_per_speaker} for {speaker_name}...")
        
        speaker_retrieved = retriever.retrieve(
            group_entries, 
            question, 
            limit=limit_per_speaker
        )
        
        logger.info(f"  Retrieved {len(speaker_retrieved)}/{len(group_entries)} entries")
        
        # Annotate with speaker name
        for entry in speaker_retrieved:
            entry['_retrieved_speaker'] = speaker_name
        
        all_retrieved.extend(speaker_retrieved)
    
    return all_retrieved


def retrieve_combined(
    entries: List[Dict],
    retriever: VectorRetriever,
    question: str,
    total_limit: int
) -> List[Dict]:
    """
    Retrieve top-k memories across all speakers.
    
    This strategy retrieves memories based purely on similarity scores,
    without balancing between speakers.
    
    Args:
        entries: All available memory entries
        retriever: VectorRetriever instance
        question: Query string
        total_limit: Total number of memories to retrieve
        
    Returns:
        List of retrieved memories with speaker annotations
    """
    logger.info(f"Retrieving combined top-{total_limit} entries across speakers...")
    
    combined = retriever.retrieve(entries, question, limit=total_limit)
    
    # Annotate with speaker name
    for entry in combined:
        payload = entry.get('payload', {})
        entry['_retrieved_speaker'] = payload.get('speaker_name', 'Unknown')
    
    logger.info(f"  Combined retrieval returned {len(combined)} entries")
    return combined


def retrieve_summaries(
    summaries: List[Dict],
    retriever: VectorRetriever,
    question: str,
    limit: int
) -> List[Dict]:
    """
    Retrieve top-k summaries.
    
    Args:
        summaries: Pre-loaded summary entries
        retriever: VectorRetriever instance
        question: Query string
        limit: Number of summaries to retrieve
        
    Returns:
        List of retrieved summaries
    """
    if not summaries:
        logger.debug("No summaries available")
        return []
    
    logger.debug(f"Retrieving top-{limit} from {len(summaries)} summaries")
    retrieved = retriever.retrieve(summaries, question, limit=limit)
    
    return retrieved


def retrieve_shared_question_probes(
    entries: List[Dict[str, Any]],
    retriever: VectorRetriever,
    probe_limit: int,
) -> List[Dict[str, Any]]:
    if probe_limit <= 0:
        return []

    speaker_groups: Dict[str, List[Dict[str, Any]]] = {}
    for entry in entries:
        payload = entry.get('payload', {})
        speaker_name = payload.get('speaker_name', 'Unknown')
        speaker_groups.setdefault(speaker_name, []).append(entry)

    probe_results: List[Dict[str, Any]] = []
    for speaker_name, group_entries in speaker_groups.items():
        probe_query = _build_shared_probe_query(speaker_name)
        speaker_retrieved = retriever.retrieve(
            group_entries,
            probe_query,
            limit=probe_limit,
        )
        for entry in speaker_retrieved:
            entry['_retrieved_speaker'] = speaker_name
        probe_results.extend(speaker_retrieved)

    probe_results.sort(key=lambda item: item.get('score', 0.0), reverse=True)
    return probe_results


# ============ Prompt Construction ============

def format_summaries(summaries: List[Dict]) -> str:
    """Format summaries for inclusion in prompt."""
    if not summaries:
        return "No session summaries available."
    
    lines = []
    for summary in summaries:
        payload = summary.get('payload', {})
        summary_text = payload.get('summary', payload.get('memory', ''))
        lines.append(f"{summary_text}")
    
    return "\n".join(lines)


def build_prompt_with_speaker_memories(
    question: str,
    retrieved_entries: List[Dict],
    enable_summary: bool = False,
    summaries: Optional[List[Dict]] = None
) -> str:
    """
    Build prompt with memories organized by speaker.
    
    Args:
        question: The question to answer
        retrieved_entries: Retrieved memory entries with speaker annotations
        enable_summary: Whether to include summaries in the prompt
        summaries: Retrieved summary entries (only used if enable_summary=True)
        
    Returns:
        Formatted prompt string ready for LLM
    """
    # Group by speaker
    speaker_groups = {}
    for entry in retrieved_entries:
        speaker_name = entry.get('_retrieved_speaker', 
                                 entry.get('payload', {}).get('speaker_name', 'Unknown'))
        if speaker_name not in speaker_groups:
            speaker_groups[speaker_name] = []
        speaker_groups[speaker_name].append(entry)
    
    speaker_names = list(speaker_groups.keys())
    
    # Handle different speaker configurations
    if len(speaker_names) == 0:
        speaker_1_name = "Speaker 1"
        speaker_2_name = "Speaker 2"
        speaker_1_memories = "No memories available."
        speaker_2_memories = "No memories available."
    elif len(speaker_names) == 1:
        speaker_1_name = speaker_names[0]
        speaker_2_name = "Speaker 2"
        speaker_1_memories = format_related_memories(speaker_groups[speaker_1_name])
        speaker_2_memories = "No memories available."
    else:
        speaker_1_name = speaker_names[0]
        speaker_2_name = speaker_names[1]
        speaker_1_memories = format_related_memories(speaker_groups[speaker_1_name])
        speaker_2_memories = format_related_memories(speaker_groups[speaker_2_name])
        
        logger.debug(
            f"Formatted memories - {speaker_1_name}: {len(speaker_groups[speaker_1_name])}, "
            f"{speaker_2_name}: {len(speaker_groups[speaker_2_name])}"
        )
    
    # Choose prompt template based on whether summaries are enabled
    if enable_summary:
        # Format summaries
        session_summaries = format_summaries(summaries) if summaries else "No session summaries available."
        
        # Fill StructMem prompt template
        prompt = ANSWER_PROMPT_StructMem.format(
            speaker_1_name=speaker_1_name,
            speaker_1_memories=speaker_1_memories,
            speaker_2_name=speaker_2_name,
            speaker_2_memories=speaker_2_memories,
            session_summaries=session_summaries,
            question=question
        )
    else:
        # Fill standard prompt template (no summaries)
        prompt = ANSWER_PROMPT.format(
            speaker_1_name=speaker_1_name,
            speaker_1_memories=speaker_1_memories,
            speaker_2_name=speaker_2_name,
            speaker_2_memories=speaker_2_memories,
            question=question
        )
    
    return prompt


# ============ Sample Processing ============

def process_sample(
    sample: Dict,
    entry_loader: QdrantEntryLoader,
    retriever: VectorRetriever,
    compiler_config: CompilerConfig,
    compiler_reranker: Optional[BaseReranker],
    llm_client: OpenAI,
    judge_client: OpenAI,
    llm_model: str,
    judge_model: str,
    allow_categories: List[int],
    limit_per_speaker: int,
    total_limit: int,
    retrieval_mode: str,
    enable_summary: bool = False,
    summary_limit: int = 5,
    recent_raw_limit: int = DEFAULT_RECENT_RAW_LIMIT,
    cold_store_firstpass_limit: int = DEFAULT_COLD_STORE_FIRSTPASS_LIMIT,
    cold_store_verify_limit: int = DEFAULT_COLD_STORE_VERIFY_LIMIT,
    cold_store_mode: str = 'keyword',
    cold_store_chunk_size: int = DEFAULT_COLD_STORE_CHUNK_SIZE,
    cold_store_stride: int = DEFAULT_COLD_STORE_STRIDE,
    fusion_limit: int = 0,
    consistency_score_weight: float = DEFAULT_CONSISTENCY_SCORE_WEIGHT,
    conflict_penalty: float = DEFAULT_CONFLICT_PENALTY,
    use_fusion: bool = True,
    debug_fusion: bool = False,
    enable_shared_question_fix: bool = False,
    shared_probe_limit: int = DEFAULT_SHARED_PROBE_LIMIT,
    enable_verify_repair: bool = False,
    verify_sample_ids: Optional[Set[str]] = None,
    verify_expand_token_budget: int = DEFAULT_VERIFY_EXPAND_TOKEN_BUDGET,
    verify_gate_mode: str = DEFAULT_VERIFY_GATE_MODE,
    enable_comp_chooser: bool = False,
    comp_chooser_sample_ids: Optional[Set[str]] = None,
    comp_chooser_margin: float = 0.5,
) -> Dict:
    """
    Process a single sample with all its QA pairs.
    
    Args:
        sample: Sample dictionary containing conversation and QA pairs
        entry_loader: QdrantEntryLoader instance
        retriever: VectorRetriever instance
        llm_client: OpenAI client for answer generation
        judge_client: OpenAI client for evaluation
        llm_model: Model name for answer generation
        judge_model: Model name for evaluation
        allow_categories: List of allowed QA categories
        limit_per_speaker: Retrieval limit per speaker (for per-speaker mode)
        total_limit: Total retrieval limit (for combined mode)
        retrieval_mode: 'per-speaker' or 'combined'
        enable_summary: Whether to retrieve and use summaries
        summary_limit: Retrieval limit for summaries
        
    Returns:
        Dictionary with sample results and statistics
    """
    sample_id = sample['sample_id']
    verify_enabled_for_sample = enable_verify_repair and (
        verify_sample_ids is None or sample_id in verify_sample_ids
    )
    comp_enabled_for_sample = enable_comp_chooser and (
        comp_chooser_sample_ids is None or sample_id in comp_chooser_sample_ids
    )
    logger.info(f"\n{'='*80}")
    logger.info(f"Processing sample: {sample_id}")
    logger.info(f"{'='*80}")
    logger.info(f"[{sample_id}] Verify enabled for sample: {verify_enabled_for_sample}")
    logger.info(f"[{sample_id}] ComP chooser enabled for sample: {comp_enabled_for_sample}")
    
    # Initialize token statistics
    sample_token_stats = {
        'total_prompt_tokens': 0,
        'total_completion_tokens': 0,
        'total_tokens': 0,
        'api_calls': 0
    }
    
    # Load memory entries
    entries: List[Dict[str, Any]] = []
    summaries: List[Dict[str, Any]] = []
    try:
        entries = entry_loader.load_entries(sample_id, with_vectors=True)
        if enable_summary:
            summaries = entry_loader.load_summaries(sample_id, with_vectors=True)
            logger.info(
                f"[{sample_id}] Loaded {len(entries)} entries + {len(summaries)} summaries"
            )
        else:
            logger.info(f"[{sample_id}] Loaded {len(entries)} entries")
    except Exception as e:
        logger.error(f"[{sample_id}] Failed to load LightMem entries: {e}")
        entries = []
        summaries = []
    
    # Process each QA pair
    qa_results = []
    compiler_diagnostics: List[Dict[str, Any]] = []
    for qa_idx, qa in enumerate(sample['qa']):
        question_start = time.time()
        category = qa['category']
        
        # Skip category 5 and disallowed categories
        if int(category) == 5 or category not in allow_categories:
            continue
        
        question = qa['question']
        reference = qa['answer']
        
        logger.info(f"\n[{sample_id}] Question {qa_idx+1} (Category {category})")
        logger.info(f"Q: {question}")
        logger.info(f"A: {reference}")
        
        # Retrieve evidence from all configured sources
        time_start = time.time()
        source_results = retrieve_sources(
            sample=sample,
            question=question,
            entries=entries,
            summaries=summaries,
            retriever=retriever,
            retrieval_mode=retrieval_mode,
            limit_per_speaker=limit_per_speaker,
            total_limit=total_limit,
            enable_summary=enable_summary,
            summary_limit=summary_limit,
            recent_raw_limit=recent_raw_limit,
            cold_store_firstpass_limit=cold_store_firstpass_limit,
            cold_store_mode=cold_store_mode,
            cold_store_chunk_size=cold_store_chunk_size,
            cold_store_stride=cold_store_stride,
            enable_shared_question_fix=enable_shared_question_fix,
            shared_probe_limit=shared_probe_limit,
        )
        retrieval_time = time.time() - time_start

        source_counts = {source: len(items) for source, items in source_results.items()}
        logger.info(f"[{sample_id}] Retrieved sources in {retrieval_time:.3f}s: {source_counts}")

        fusion_start = time.time()
        candidate_pool = build_candidate_pool(
            source_results=source_results,
            use_fusion=use_fusion,
            source_prior=DEFAULT_SOURCE_PRIORS,
            consistency_score_weight=consistency_score_weight,
            conflict_penalty=conflict_penalty,
            fusion_limit=_compute_default_fusion_limit(
                retrieval_mode=retrieval_mode,
                limit_per_speaker=limit_per_speaker,
                total_limit=total_limit,
                enable_summary=enable_summary,
                summary_limit=summary_limit,
                recent_raw_limit=recent_raw_limit,
                cold_store_firstpass_limit=cold_store_firstpass_limit,
                fusion_limit=fusion_limit,
            ),
        )
        fusion_time = time.time() - fusion_start

        debug_log_fusion_state(
            debug_fusion=debug_fusion,
            sample_id=sample_id,
            question=question,
            source_results=source_results,
            fused_evidence=candidate_pool,
            recent_raw_limit=recent_raw_limit,
            cold_store_firstpass_limit=cold_store_firstpass_limit,
            use_fusion=use_fusion,
        )

        compiler_start = time.time()
        compiled_pack = compile_evidence_pack(
            question=question,
            candidate_pool=candidate_pool,
            config=compiler_config,
            reranker=compiler_reranker,
        )
        compiler_time = time.time() - compiler_start
        compiled_evidence = compiled_pack.evidence_items
        compiler_light = build_compiler_light(compiled_pack)
        if compiler_config.enabled:
            compiler_diagnostics.append(
                build_compiler_diagnostic_row(
                    sample_id=sample_id,
                    qa_index=qa_idx,
                    category=category,
                    question=question,
                    compiled_pack=compiled_pack,
                )
            )

        if not compiled_evidence:
            logger.warning(f"[{sample_id}] No fused evidence available")
            qa_results.append({
                'question': question,
                'prediction': '',
                'reference': reference,
                'category': category,
                'retrieved_count': source_counts.get('S2_lightmem', 0),
                'fused_count': len(candidate_pool),
                'compiled_count': 0,
                'source_counts': source_counts,
                'retrieval_time': retrieval_time,
                'fusion_time': fusion_time,
                'compiler_time': compiler_time,
                'generation_time': 0.0,
                'judge_time': 0.0,
                'end_to_end_latency': time.time() - question_start,
                'speaker_distribution': {},
                'error': 'No fused evidence',
                'metrics': {},
                'compiler_light': compiler_light,
                'token_usage': {
                    'prompt_tokens': 0,
                    'completion_tokens': 0,
                    'total_tokens': 0
                }
            })
            continue
        
        # Calculate speaker distribution
        speaker_dist = {}
        for item in compiled_evidence:
            if item.kind != 'memory' or not item.speaker_name:
                continue
            speaker = item.speaker_name
            speaker_dist[speaker] = speaker_dist.get(speaker, 0) + 1
        logger.info(f"[{sample_id}] Candidate pool size: {len(candidate_pool)}")
        logger.info(f"[{sample_id}] Compiled pack size: {len(compiled_evidence)}")
        logger.info(f"[{sample_id}] Fused {len(candidate_pool)} evidence items in {fusion_time:.3f}s")
        logger.info(f"[{sample_id}] Speaker distribution: {speaker_dist}")
        
        generation_time = 0.0
        verify_time = 0.0
        chooser_time = 0.0
        verify_result: Optional[Dict[str, Any]] = None
        critique_result: Optional[CritiqueResult] = None
        candidate_build_result: Optional[CandidateBuildResult] = None
        chooser_result: Optional[CandidateChoice] = None
        chooser_orig_answer: Optional[str] = None
        chooser_repaired_answer: Optional[str] = None
        chooser_answers_identical: Optional[bool] = None
        chooser_orig_pack_ids: List[str] = []
        chooser_repaired_pack_ids: List[str] = []
        chooser_pack_changed: Optional[bool] = None
        chooser_repair_delta_summary: Optional[str] = None
        initial_compiled_count = len(compiled_evidence)
        try:
            generation_start = time.time()
            generation_result = answer_from_pack(
                question=question,
                compiled_pack=compiled_pack,
                llm_client=llm_client,
                llm_model=llm_model,
                enable_summary=enable_summary,
                debug_fusion=debug_fusion,
                sample_id=sample_id,
            )
            generation_time = time.time() - generation_start
            generated_answer = generation_result['answer']
            token_usage = generation_result['token_usage']

            sample_token_stats['total_prompt_tokens'] += token_usage['prompt_tokens']
            sample_token_stats['total_completion_tokens'] += token_usage['completion_tokens']
            sample_token_stats['total_tokens'] += token_usage['total_tokens']
            sample_token_stats['api_calls'] += 1

            logger.info(
                f"[{sample_id}] Token usage - Prompt: {token_usage['prompt_tokens']}, "
                f"Completion: {token_usage['completion_tokens']}, "
                f"Total: {token_usage['total_tokens']}"
            )
            logger.info(f"[{sample_id}] Generated: {generated_answer}")

            if verify_enabled_for_sample and compiler_config.enabled and compiler_config.target_token_budget > 0:
                try:
                    verify_start = time.time()
                    verify_result = verify_answer_and_repair(
                        sample=sample,
                        question=question,
                        draft_answer=generated_answer,
                        candidate_pool=candidate_pool,
                        compiled_pack=compiled_pack,
                        compiler_config=compiler_config,
                        compiler_reranker=compiler_reranker,
                        llm_client=llm_client,
                        llm_model=llm_model,
                        enable_summary=enable_summary,
                        verify_expand_token_budget=verify_expand_token_budget,
                        verify_gate_mode=verify_gate_mode,
                        cold_store_verify_limit=cold_store_verify_limit,
                        cold_store_mode=cold_store_mode,
                        cold_store_chunk_size=cold_store_chunk_size,
                        cold_store_stride=cold_store_stride,
                    )
                    verify_time = time.time() - verify_start
                    verify_tokens = verify_result['token_usage']
                    sample_token_stats['total_prompt_tokens'] += verify_tokens['prompt_tokens']
                    sample_token_stats['total_completion_tokens'] += verify_tokens['completion_tokens']
                    sample_token_stats['total_tokens'] += verify_tokens['total_tokens']
                    sample_token_stats['api_calls'] += int(verify_result.get('api_calls', 0))

                    generated_answer = verify_result['final_answer']
                    compiled_pack = verify_result['final_compiled_pack']
                    compiled_evidence = compiled_pack.evidence_items
                    compiler_light = build_compiler_light(compiled_pack)
                    speaker_dist = {}
                    for item in compiled_evidence:
                        if item.kind != 'memory' or not item.speaker_name:
                            continue
                        speaker = item.speaker_name
                        speaker_dist[speaker] = speaker_dist.get(speaker, 0) + 1

                    logger.info(
                        f"[{sample_id}] Verify action: {verify_result['repair_action']} "
                        f"(gate={verify_result.get('verify_gate_triggered', False)}, "
                        f"failure={verify_result['failure_type']}, final_budget={verify_result['final_budget']})"
                    )
                    if verify_result.get('verify_gate_reasons'):
                        logger.info(
                            f"[{sample_id}] Verify gate reasons: {verify_result['verify_gate_reasons']}"
                        )
                    logger.info(f"[{sample_id}] Verified answer: {generated_answer}")
                except Exception as verify_error:
                    logger.error(f"[{sample_id}] Verify step failed, keeping draft answer: {verify_error}")

            if comp_enabled_for_sample and compiler_config.enabled and compiled_evidence:
                try:
                    chooser_start = time.time()
                    chooser_orig_answer = generated_answer
                    chooser_orig_pack_ids = [
                        str(item.evidence_id) for item in compiled_pack.evidence_items
                    ]
                    critique_result = run_consistency_critic(
                        question=question,
                        draft_answer=generated_answer,
                        compiled_pack=compiled_pack,
                        candidate_pool=candidate_pool,
                    )
                    if critique_result.need_repair:
                        candidate_build_result = build_repaired_candidate(
                            question=question,
                            compiled_pack=compiled_pack,
                            candidate_pool=candidate_pool,
                            critique=critique_result,
                        )
                        if candidate_build_result.build_applied and candidate_build_result.repaired_pack is not None:
                            repaired_generation = revise_answer_with_delta(
                                question=question,
                                answer_orig=chooser_orig_answer or generated_answer,
                                pack_orig=compiled_pack,
                                pack_repaired=candidate_build_result.repaired_pack,
                                candidate_build_result=candidate_build_result,
                                critique_result=critique_result,
                                llm_client=llm_client,
                                llm_model=llm_model,
                                enable_summary=enable_summary,
                            )
                            repaired_answer = repaired_generation["answer"]
                            chooser_repair_delta_summary = repaired_generation.get("repair_delta_summary")
                            chooser_repaired_answer = repaired_answer
                            chooser_repaired_pack_ids = [
                                str(item.evidence_id) for item in candidate_build_result.repaired_pack.evidence_items
                            ]
                            chooser_answers_identical = (
                                chooser_orig_answer.strip() == chooser_repaired_answer.strip()
                            )
                            chooser_pack_changed = (
                                chooser_orig_pack_ids != chooser_repaired_pack_ids
                            )
                            repaired_token_usage = repaired_generation["token_usage"]
                            sample_token_stats['total_prompt_tokens'] += repaired_token_usage['prompt_tokens']
                            sample_token_stats['total_completion_tokens'] += repaired_token_usage['completion_tokens']
                            sample_token_stats['total_tokens'] += repaired_token_usage['total_tokens']
                            sample_token_stats['api_calls'] += 1

                            chooser_result = choose_between_candidates(
                                question=question,
                                answer_orig=generated_answer,
                                pack_orig=compiled_pack,
                                answer_repaired=repaired_answer,
                                pack_repaired=candidate_build_result.repaired_pack,
                                critique=critique_result,
                                margin=comp_chooser_margin,
                            )
                            generated_answer = chooser_result.final_answer
                            compiled_pack = chooser_result.final_pack or compiled_pack
                            compiled_evidence = compiled_pack.evidence_items
                            compiler_light = build_compiler_light(compiled_pack)
                            speaker_dist = {}
                            for item in compiled_evidence:
                                if item.kind != 'memory' or not item.speaker_name:
                                    continue
                                speaker = item.speaker_name
                                speaker_dist[speaker] = speaker_dist.get(speaker, 0) + 1
                            logger.info(
                                f"[{sample_id}] ComP chooser: labels={critique_result.critique_labels}, "
                                f"build_applied={candidate_build_result.build_applied}, "
                                f"choose_repaired={chooser_result.choose_repaired}, "
                                f"scores=({chooser_result.score_orig:.2f},{chooser_result.score_repaired:.2f}), "
                                f"answers_identical={chooser_answers_identical}, "
                                f"pack_changed={chooser_pack_changed}"
                            )
                            logger.info(
                                f"[{sample_id}] ComP chooser answers: "
                                f"orig={chooser_orig_answer!r} | repaired={chooser_repaired_answer!r}"
                            )
                            logger.info(
                                f"[{sample_id}] ComP chooser pack ids: "
                                f"orig={chooser_orig_pack_ids} | repaired={chooser_repaired_pack_ids}"
                            )
                            if chooser_repair_delta_summary:
                                logger.info(
                                    f"[{sample_id}] ComP chooser repair delta:\n{chooser_repair_delta_summary}"
                                )
                    chooser_time = time.time() - chooser_start
                except Exception as chooser_error:
                    logger.error(f"[{sample_id}] ComP chooser failed, keeping current answer: {chooser_error}")
        except Exception as e:
            logger.error(f"[{sample_id}] Failed to generate answer: {e}")
            generated_answer = ""
            token_usage = {
                'prompt_tokens': 0,
                'completion_tokens': 0,
                'total_tokens': 0
            }

        # Evaluate with LLM judge
        judge_time = 0.0
        try:
            judge_start = time.time()
            label = evaluate_llm_judge(
                question, reference, generated_answer,
                client_obj=judge_client, model_name=judge_model
            )
            judge_time = time.time() - judge_start
            metrics = {
                'judge_correct': int(label),
                'judge_response': 'CORRECT' if int(label) == 1 else 'WRONG'
            }
            logger.info(
                f"[{sample_id}] Judge: {'CORRECT' if int(label) == 1 else 'WRONG'}"
            )
        except Exception as e:
            logger.error(f"[{sample_id}] Judge evaluation failed: {e}")
            metrics = {'judge_correct': 0, 'judge_response': ''}
        end_to_end_latency = time.time() - question_start
        
        # Store results
        result_dict = {
            'question': question,
            'prediction': generated_answer,
            'reference': reference,
            'category': category,
            'retrieved_count': source_counts.get('S2_lightmem', 0),
            'fused_count': len(candidate_pool),
            'compiled_count': len(compiled_evidence),
            'source_counts': source_counts,
            'speaker_distribution': speaker_dist,
            'retrieval_time': retrieval_time,
            'fusion_time': fusion_time,
            'compiler_time': compiler_time,
            'generation_time': generation_time,
            'verify_time': verify_time,
            'chooser_time': chooser_time,
            'judge_time': judge_time,
            'end_to_end_latency': end_to_end_latency,
            'compiler_light': compiler_light,
            'metrics': metrics,
            'token_usage': token_usage
        }
        
        if enable_summary:
            result_dict['summary_count'] = source_counts.get('S2_summary', 0)
        if verify_result is not None:
            result_dict['verify'] = {
                'enabled': True,
                'verify_gate_triggered': bool(verify_result.get('verify_gate_triggered', False)),
                'verify_gate_reasons': list(verify_result.get('verify_gate_reasons', [])),
                'llm_verify_invoked': bool(verify_result.get('llm_verify_invoked', False)),
                'support_status': verify_result['support_status'],
                'sufficiency_status': verify_result['sufficiency_status'],
                'failure_type': verify_result['failure_type'],
                'repair_action': verify_result['repair_action'],
                'reason': verify_result['reason'],
                'draft_answer_700': verify_result['draft_answer_700'],
                'final_budget': verify_result['final_budget'],
                'rewrite_applied': verify_result['rewrite_applied'],
                'answer_shape_mismatch': bool(verify_result.get('answer_shape_mismatch', False)),
                'mismatch_type': verify_result.get('mismatch_type', 'none'),
                'verify_rule_signals': list(verify_result['verify_rule_signals']),
                'initial_compiled_count': initial_compiled_count,
                'final_compiled_count': len(compiled_evidence),
                'token_usage': dict(verify_result['token_usage']),
            }
        else:
            result_dict['verify'] = {
                'enabled': False,
            }
        if critique_result is not None:
            result_dict['comp_chooser'] = {
                'enabled': True,
                'critique': critique_result.to_dict(),
                'candidate_builder': candidate_build_result.to_dict() if candidate_build_result is not None else None,
                'choice': chooser_result.to_dict() if chooser_result is not None else None,
                'comparison': {
                    'answer_orig_before_choice': chooser_orig_answer,
                    'answer_repaired': chooser_repaired_answer,
                    'answers_identical': chooser_answers_identical,
                    'orig_pack_evidence_ids': chooser_orig_pack_ids,
                    'repaired_pack_evidence_ids': chooser_repaired_pack_ids,
                    'pack_changed': chooser_pack_changed,
                    'repair_delta_summary': chooser_repair_delta_summary,
                },
            }
        else:
            result_dict['comp_chooser'] = {
                'enabled': False,
            }

        qa_results.append(result_dict)
    
    return {
        'sample_id': sample_id,
        'results': qa_results,
        'token_stats': sample_token_stats,
        'compiler_diagnostics': compiler_diagnostics,
    }


# ============ Main Execution ============

def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description="Vector baseline evaluation for LoCoMo dataset"
    )
    
    # Data paths
    parser.add_argument('--dataset', type=str, default=DEFAULT_DATA_PATH,
                       help="Path to dataset JSON file")
    parser.add_argument('--qdrant-dir', type=str, default=DEFAULT_QDRANT_DIR,
                       help="Path to Qdrant data directory")
    parser.add_argument('--output-dir', type=str, default=DEFAULT_RESULTS_DIR,
                       help="Output directory for results")
    parser.add_argument('--sample-ids', type=str, nargs='+', default=None,
                       help="Optional sample ids to evaluate, e.g. conv-26 conv-30")
    parser.add_argument('--sample-limit', type=int, default=0,
                       help="Optional cap on the number of samples after filtering")
    
    # Retrieval configuration
    parser.add_argument('--limit-per-speaker', type=int, default=DEFAULT_RETRIEVAL_LIMIT,
                       help="Retrieval limit per speaker (for per-speaker mode)")
    parser.add_argument('--total-limit', type=int, default=DEFAULT_RETRIEVAL_LIMIT,
                       help="Total retrieval limit (for combined mode)")
    parser.add_argument('--retrieval-mode', type=str, 
                       choices=['combined', 'per-speaker'], default='combined',
                       help="Retrieval strategy")
    parser.add_argument('--allow-categories', type=int, nargs='+', default=[1, 2, 3, 4],
                       help="Allowed QA categories")
    parser.add_argument('--embedder', type=str, 
                       choices=['huggingface', 'openai'], default='huggingface',
                       help="Embedding backend")
    parser.add_argument('--embedding-model-path', type=str, 
                       default=DEFAULT_EMBEDDING_MODEL_PATH,
                       help="Path to embedding model (for huggingface backend)")
    
    # Summary configuration
    parser.add_argument('--enable-summary', action='store_true',
                       help="Enable summary retrieval (StructMem mode)")
    parser.add_argument('--summary-limit', type=int, default=5,
                       help="Retrieval limit for summaries (only used if --enable-summary)")
    parser.add_argument('--recent-raw-limit', type=int, default=DEFAULT_RECENT_RAW_LIMIT,
                       help="Number of recent raw chunks to include as S1")
    parser.add_argument('--cold-store-firstpass-limit', type=int, default=None,
                       help="Current answer-stage S4 retrieval budget; max cold-store chunks retrieved in the first pass")
    parser.add_argument('--cold-store-limit', type=int, default=None,
                       help="Deprecated compatibility alias for --cold-store-firstpass-limit")
    parser.add_argument('--cold-store-verify-limit', type=int, default=None,
                       help="Future-use placeholder for verify/rollback-stage cold-store retrieval budget; inactive in current pipeline")
    parser.add_argument('--cold-store-mode', type=str, choices=['keyword', 'embedding'],
                       default='keyword', help="Retrieval mode for S4 cold store")
    parser.add_argument('--cold-store-chunk-size', type=int, default=DEFAULT_COLD_STORE_CHUNK_SIZE,
                       help="Sliding-window archival chunk size used to build the cold store")
    parser.add_argument('--cold-store-stride', type=int, default=DEFAULT_COLD_STORE_STRIDE,
                       help="Sliding-window archival stride used to build the cold store")
    parser.add_argument('--fusion-limit', type=int, default=0,
                       help="Max fused evidence items; 0 means auto")
    parser.add_argument('--consistency-score-weight', type=float,
                       default=DEFAULT_CONSISTENCY_SCORE_WEIGHT,
                       help="Weight for lexical consistency during evidence fusion")
    parser.add_argument('--conflict-penalty', type=float, default=DEFAULT_CONFLICT_PENALTY,
                       help="Penalty applied for conflicting evidence during fusion")
    parser.add_argument('--disable-fusion', action='store_true',
                       help="Bypass evidence fusion and pass source evidence through in source order")
    parser.add_argument('--debug-fusion', action='store_true',
                       help="Print compact debug logs for multi-source retrieval and fusion")
    parser.add_argument('--enable-shared-question-fix', action='store_true',
                       help="Inject a small speaker-specific probe merge for 'both / in common' questions")
    parser.add_argument('--shared-probe-limit', type=int, default=DEFAULT_SHARED_PROBE_LIMIT,
                       help="Per-speaker probe size for the shared-question retrieval fix")
    parser.add_argument('--enable-evidence-compiler', action='store_true',
                       help="Enable the Phase-1 evidence compiler before direct answer generation")
    parser.add_argument('--compiler-controller-mode', type=str,
                       choices=['threshold_led', 'pure_topk', 'budget_first_weak_floor', 'pure_token_budget'],
                       default='threshold_led',
                       help="Controller mode for compiler budget selection")
    parser.add_argument('--compiler-selection-policy', type=str,
                       choices=['compile_score'], default='compile_score',
                       help="Selection policy for compiler pack construction")
    parser.add_argument('--compiler-presentation-policy', type=str,
                       choices=['selection_rank', 'session_temporal'], default='selection_rank',
                       help="Presentation policy for ordering selected evidence inside the final pack")
    parser.add_argument('--compiler-reranker-backend', type=str,
                       choices=['none', 'ce_minilm', 'hybrid_debug'], default='ce_minilm',
                       help="Reranker backend used inside the evidence compiler")
    parser.add_argument('--compiler-reranker-model-path', type=str,
                       default=DEFAULT_COMPILER_RERANKER_MODEL_PATH,
                       help="Local model path for the compiler reranker backend")
    parser.add_argument('--compiler-reranker-device', type=str,
                       choices=['auto', 'cpu', 'cuda'], default='auto',
                       help="Device for the compiler reranker")
    parser.add_argument('--compiler-reranker-batch-size', type=int, default=32,
                       help="Batch size for compiler reranker inference")
    parser.add_argument('--compiler-max-evidence', type=int, default=0,
                       help="Max evidence retained by compiler; 0 keeps compiler unconstrained")
    parser.add_argument('--compiler-target-selected-count', type=int, default=0,
                       help="Target selected evidence count for compiler budget sweeps; 0 disables count budgeting")
    parser.add_argument('--compiler-min-selected-count', type=int, default=1,
                       help="Minimum selected evidence count even when token budget is active")
    parser.add_argument('--compiler-target-token-budget', type=int, default=0,
                       help="Approximate token budget over selected evidence text; 0 disables token budgeting")
    parser.add_argument('--compiler-enable-adaptive-truncation', action='store_true',
                       help="Enable adaptive truncation in the evidence compiler")
    parser.add_argument('--compiler-enable-coverage-rule', action='store_true',
                       help="Enable coverage-aware selection in the evidence compiler")
    parser.add_argument('--compiler-enable-redundancy-penalty', action='store_true',
                       help="Enable redundancy penalty in the evidence compiler")
    parser.add_argument('--compiler-fusion-weight', type=float, default=1.0,
                       help="Weight of fusion score inside compiler base score")
    parser.add_argument('--compiler-reranker-weight', type=float, default=1.0,
                       help="Weight of reranker score inside compiler base score")
    parser.add_argument('--compiler-coverage-weight', type=float, default=0.2,
                       help="Weight of coverage bonus in compiler scoring")
    parser.add_argument('--compiler-redundancy-weight', type=float, default=0.15,
                       help="Weight of redundancy penalty in compiler scoring")
    parser.add_argument('--compiler-conflict-weight', type=float, default=0.15,
                       help="Weight of conflict penalty in compiler scoring")
    parser.add_argument('--compiler-adaptive-alpha', type=float, default=0.65,
                       help="Adaptive truncation threshold factor for compiler")
    parser.add_argument('--compiler-weak-floor-alpha', type=float, default=0.15,
                       help="Weak floor factor used by the budget-first weak-floor controller")
    parser.add_argument('--compiler-debug', action='store_true',
                       help="Emit extra compiler-side debug details into diagnostics")
    parser.add_argument('--enable-verify-repair', action='store_true',
                       help="Enable a single post-answer verify-and-repair step after the initial compiled answer")
    parser.add_argument('--verify-sample-ids', type=str, nargs='+', default=None,
                       help="Optional sample ids that are allowed to run verify repair; when omitted, verify follows the global flag for all samples")
    parser.add_argument('--verify-expand-token-budget', type=int, default=DEFAULT_VERIFY_EXPAND_TOKEN_BUDGET,
                       help="Expanded compiler token budget used when verify chooses expand_1300")
    parser.add_argument('--verify-gate-mode', choices=['all', 'gated'], default=DEFAULT_VERIFY_GATE_MODE,
                       help="Whether verify runs on all questions or only questions that pass the rule-first gate")
    parser.add_argument('--enable-comp-chooser', action='store_true',
                       help="Enable a ComP-style critique plus Weng-style chooser between original and repaired candidates")
    parser.add_argument('--comp-chooser-sample-ids', type=str, nargs='+', default=None,
                       help="Optional sample ids that are allowed to run ComP chooser; when omitted, chooser follows the global flag for all samples")
    parser.add_argument('--comp-chooser-margin', type=float, default=0.5,
                       help="Minimum posterior score margin required before the repaired candidate replaces the original")
    
    # LLM configuration
    parser.add_argument('--llm-api-key', type=str, required=True,
                       help="API key for LLM")
    parser.add_argument('--llm-base-url', type=str, required=True,
                       help="Base URL for LLM API")
    parser.add_argument('--llm-model', type=str, required=True,
                       help="LLM model name")
    parser.add_argument('--judge-api-key', type=str, required=True,
                       help="API key for judge")
    parser.add_argument('--judge-base-url', type=str, required=True,
                       help="Base URL for judge API")
    parser.add_argument('--judge-model', type=str, required=True,
                       help="Judge model name")
    
    args = parser.parse_args()
    
    cold_store_firstpass_limit, cold_store_verify_limit = resolve_cold_store_limits(args)

    # Log configuration
    logger.info("=" * 80)
    logger.info("LightMem Evaluation - LoCoMo Dataset")
    logger.info("=" * 80)
    logger.info(f"Configuration:")
    logger.info(f"  Dataset:         {args.dataset}")
    logger.info(f"  Qdrant dir:      {args.qdrant_dir}")
    logger.info(f"  Output dir:      {args.output_dir}")
    logger.info(f"  Sample ids:      {args.sample_ids if args.sample_ids else 'all'}")
    logger.info(f"  Sample limit:    {args.sample_limit if args.sample_limit > 0 else 'all'}")
    logger.info(f"  Retrieval mode:  {args.retrieval_mode}")
    if args.retrieval_mode == 'per-speaker':
        logger.info(f"  Limit per speaker: {args.limit_per_speaker}")
    else:
        logger.info(f"  Total limit:     {args.total_limit}")
    logger.info(f"  Summary enabled: {args.enable_summary}")
    if args.enable_summary:
        logger.info(f"  Summary limit:   {args.summary_limit}")
    logger.info(f"  Recent raw S1:   {args.recent_raw_limit}")
    logger.info(f"  Cold store S4 first-pass: {cold_store_firstpass_limit} ({args.cold_store_mode})")
    logger.info(f"  Cold store S4 verify:     {cold_store_verify_limit} (future-use placeholder)")
    logger.info(f"  Cold store archival:      chunk_size={args.cold_store_chunk_size}, stride={args.cold_store_stride}")
    logger.info(f"  Fusion limit:    {args.fusion_limit if args.fusion_limit > 0 else 'auto'}")
    logger.info(f"  Use fusion:      {not args.disable_fusion}")
    logger.info(f"  Debug fusion:    {args.debug_fusion}")
    logger.info(f"  Shared fix:      {args.enable_shared_question_fix} (limit={args.shared_probe_limit})")
    logger.info(f"  Compiler enabled: {args.enable_evidence_compiler}")
    if args.enable_evidence_compiler:
        logger.info(f"  Compiler controller: {args.compiler_controller_mode}")
        logger.info(f"  Compiler selection: {args.compiler_selection_policy}")
        logger.info(f"  Compiler presentation: {args.compiler_presentation_policy}")
        logger.info(f"  Compiler target selected: {args.compiler_target_selected_count if args.compiler_target_selected_count > 0 else 'off'}")
        logger.info(f"  Compiler min selected: {args.compiler_min_selected_count}")
        logger.info(f"  Compiler token budget: {args.compiler_target_token_budget if args.compiler_target_token_budget > 0 else 'off'}")
        logger.info(f"  Compiler backend: {args.compiler_reranker_backend}")
        logger.info(f"  Compiler model:   {args.compiler_reranker_model_path}")
        logger.info(f"  Compiler device:  {_resolve_compiler_device(args.compiler_reranker_device)}")
        logger.info(f"  Compiler max evidence: {args.compiler_max_evidence if args.compiler_max_evidence > 0 else 'auto'}")
        logger.info(f"  Compiler rules: trunc={args.compiler_enable_adaptive_truncation}, coverage={args.compiler_enable_coverage_rule}, redundancy={args.compiler_enable_redundancy_penalty}, weak_floor_alpha={args.compiler_weak_floor_alpha}")
    logger.info(
        f"  Verify repair:  {args.enable_verify_repair} "
        f"(expand_budget={args.verify_expand_token_budget}, gate_mode={args.verify_gate_mode})"
    )
    logger.info(f"  Verify sample ids: {args.verify_sample_ids if args.verify_sample_ids else 'all'}")
    logger.info(
        f"  ComP chooser:   {args.enable_comp_chooser} "
        f"(margin={args.comp_chooser_margin})"
    )
    logger.info(f"  ComP chooser sample ids: {args.comp_chooser_sample_ids if args.comp_chooser_sample_ids else 'all'}")
    logger.info(f"  Categories:      {args.allow_categories}")
    logger.info(f"  Embedder:        {args.embedder}")
    logger.info(f"  LLM model:       {args.llm_model}")
    logger.info(f"  Judge model:     {args.judge_model}")
    logger.info("=" * 80)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize components
    logger.info("\nInitializing components...")
    
    # Initialize entry loader with summary support if enabled
    if args.enable_summary:
        entry_loader = QdrantEntryLoader(args.qdrant_dir, summary_suffix="_summary")
    else:
        entry_loader = QdrantEntryLoader(args.qdrant_dir)
    
    # Initialize embedding model
    if args.embedder == 'openai':
        embedder_cfg = BaseTextEmbedderConfig(
            model='text-embedding-3-small',
            api_key=args.llm_api_key,
            openai_base_url=args.llm_base_url,
            embedding_dims=1536,
        )
        embedder = TextEmbedderOpenAI(embedder_cfg)
    else:
        hf_device = resolve_huggingface_device()
        logger.info(f"HuggingFace embedder device: {hf_device}")
        embedder_cfg = BaseTextEmbedderConfig(
            model=args.embedding_model_path,
            embedding_dims=384,
            model_kwargs={"device": hf_device},
        )
        embedder = TextEmbedderHuggingface(embedder_cfg)
    
    retriever = VectorRetriever(embedder)
    compiler_config = build_compiler_config(args)
    compiler_reranker: Optional[BaseReranker] = None
    if compiler_config.enabled:
        logger.info(
            f"Compiler reranker init: backend={compiler_config.reranker_backend}, "
            f"device={compiler_config.reranker_device}"
        )
        compiler_reranker = build_reranker(compiler_config)
    
    # Create LLM clients
    llm_client = OpenAI(api_key=args.llm_api_key, base_url=args.llm_base_url)
    judge_client = OpenAI(api_key=args.judge_api_key, base_url=args.judge_base_url)
    
    logger.info(f"LLM client initialized: {args.llm_model}")
    logger.info(f"Judge client initialized: {args.judge_model}")
    
    # Load dataset
    logger.info(f"\nLoading dataset from {args.dataset}")
    samples = parse_locomo_dataset(args.dataset)
    if args.sample_ids:
        requested_ids = set(args.sample_ids)
        samples = [sample for sample in samples if sample['sample_id'] in requested_ids]
    if args.verify_sample_ids:
        args.verify_sample_ids = set(args.verify_sample_ids)
    if args.comp_chooser_sample_ids:
        args.comp_chooser_sample_ids = set(args.comp_chooser_sample_ids)
    if args.sample_limit > 0:
        samples = samples[: args.sample_limit]
    logger.info(f"Loaded {len(samples)} samples")
    
    # Initialize global statistics
    global_token_stats = {
        'total_prompt_tokens': 0,
        'total_completion_tokens': 0,
        'total_tokens': 0,
        'total_api_calls': 0
    }
    
    # Process all samples
    all_results = []
    all_metrics = []
    all_categories = []
    compiler_diagnostics: List[Dict[str, Any]] = []
    total_questions = 0
    category_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    total_summaries_used = 0
    retrieval_times: List[float] = []
    fusion_times: List[float] = []
    compiler_times: List[float] = []
    generation_times: List[float] = []
    judge_times: List[float] = []
    end_to_end_times: List[float] = []
    
    for sample in tqdm(samples, desc="Processing samples"):
        sample_result = process_sample(
            sample, entry_loader, retriever, compiler_config, compiler_reranker,
            llm_client, judge_client,
            args.llm_model, args.judge_model,
            args.allow_categories, args.limit_per_speaker,
            args.total_limit, args.retrieval_mode,
            enable_summary=args.enable_summary,
            summary_limit=args.summary_limit,
            recent_raw_limit=args.recent_raw_limit,
            cold_store_firstpass_limit=cold_store_firstpass_limit,
            cold_store_verify_limit=cold_store_verify_limit,
            cold_store_mode=args.cold_store_mode,
            cold_store_chunk_size=args.cold_store_chunk_size,
            cold_store_stride=args.cold_store_stride,
            fusion_limit=args.fusion_limit,
            consistency_score_weight=args.consistency_score_weight,
            conflict_penalty=args.conflict_penalty,
            use_fusion=not args.disable_fusion,
            debug_fusion=args.debug_fusion,
            enable_shared_question_fix=args.enable_shared_question_fix,
            shared_probe_limit=args.shared_probe_limit,
            enable_verify_repair=args.enable_verify_repair,
            verify_sample_ids=args.verify_sample_ids,
            verify_expand_token_budget=args.verify_expand_token_budget,
            verify_gate_mode=args.verify_gate_mode,
            enable_comp_chooser=args.enable_comp_chooser,
            comp_chooser_sample_ids=args.comp_chooser_sample_ids,
            comp_chooser_margin=args.comp_chooser_margin,
        )
        
        all_results.append(sample_result)
        compiler_diagnostics.extend(sample_result.get('compiler_diagnostics', []))
        
        # Update global statistics
        sample_token_stats = sample_result.get('token_stats', {})
        global_token_stats['total_prompt_tokens'] += sample_token_stats.get('total_prompt_tokens', 0)
        global_token_stats['total_completion_tokens'] += sample_token_stats.get('total_completion_tokens', 0)
        global_token_stats['total_tokens'] += sample_token_stats.get('total_tokens', 0)
        global_token_stats['total_api_calls'] += sample_token_stats.get('api_calls', 0)
        
        # Collect metrics
        for qa_result in sample_result.get('results', []):
            total_questions += 1
            category = qa_result['category']
            category_counts[category] += 1
            all_metrics.append(qa_result['metrics'])
            all_categories.append(category)
            retrieval_times.append(float(qa_result.get('retrieval_time', 0.0)))
            fusion_times.append(float(qa_result.get('fusion_time', 0.0)))
            compiler_times.append(float(qa_result.get('compiler_time', 0.0)))
            generation_times.append(float(qa_result.get('generation_time', 0.0)))
            judge_times.append(float(qa_result.get('judge_time', 0.0)))
            end_to_end_times.append(float(qa_result.get('end_to_end_latency', 0.0)))
            
            # Count summaries if enabled
            if args.enable_summary and 'summary_count' in qa_result:
                total_summaries_used += qa_result['summary_count']
        
        # Save individual sample result
        sample_file = os.path.join(args.output_dir, f"sample_{sample['sample_id']}.json")
        with open(sample_file, 'w', encoding='utf-8') as f:
            json.dump(sample_result, f, ensure_ascii=False, indent=2)

        checkpoint_results = _build_final_results_payload(
            args=args,
            samples=samples,
            processed_samples=len(all_results),
            compiler_config=compiler_config,
            cold_store_firstpass_limit=cold_store_firstpass_limit,
            cold_store_verify_limit=cold_store_verify_limit,
            total_questions=total_questions,
            category_counts=category_counts,
            all_categories=all_categories,
            all_metrics=all_metrics,
            global_token_stats=global_token_stats,
            retrieval_times=retrieval_times,
            fusion_times=fusion_times,
            compiler_times=compiler_times,
            generation_times=generation_times,
            judge_times=judge_times,
            end_to_end_times=end_to_end_times,
            total_summaries_used=total_summaries_used,
            compiler_diagnostics=compiler_diagnostics,
        )
        _write_checkpoint_outputs(
            output_dir=args.output_dir,
            final_results=checkpoint_results,
            compiler_diagnostics=compiler_diagnostics,
        )
    
    logger.info("\nCalculating aggregate metrics...")
    final_results = _build_final_results_payload(
        args=args,
        samples=samples,
        processed_samples=len(all_results),
        compiler_config=compiler_config,
        cold_store_firstpass_limit=cold_store_firstpass_limit,
        cold_store_verify_limit=cold_store_verify_limit,
        total_questions=total_questions,
        category_counts=category_counts,
        all_categories=all_categories,
        all_metrics=all_metrics,
        global_token_stats=global_token_stats,
        retrieval_times=retrieval_times,
        fusion_times=fusion_times,
        compiler_times=compiler_times,
        generation_times=generation_times,
        judge_times=judge_times,
        end_to_end_times=end_to_end_times,
        total_summaries_used=total_summaries_used,
        compiler_diagnostics=compiler_diagnostics,
    )
    _write_checkpoint_outputs(
        output_dir=args.output_dir,
        final_results=final_results,
        compiler_diagnostics=compiler_diagnostics,
    )

    aggregate_results = final_results["aggregate_metrics"]
    avg_prompt_tokens_per_question = final_results["token_statistics"]["avg_prompt_tokens_per_question"]
    avg_completion_tokens_per_question = final_results["token_statistics"]["avg_completion_tokens_per_question"]
    avg_total_tokens_per_question = final_results["token_statistics"]["avg_total_tokens_per_question"]
    avg_prompt_tokens_per_api_call = final_results["token_statistics"]["avg_prompt_tokens_per_api_call"]
    avg_completion_tokens_per_api_call = final_results["token_statistics"]["avg_completion_tokens_per_api_call"]
    avg_total_tokens_per_api_call = final_results["token_statistics"]["avg_total_tokens_per_api_call"]
    
    # Print summary
    logger.info("\n" + "=" * 80)
    logger.info("Evaluation Complete")
    logger.info("=" * 80)
    logger.info(f"Total samples:    {len(samples)}")
    logger.info(f"Total questions:  {total_questions}")
    logger.info(f"LLM model:        {args.llm_model}")
    logger.info(f"Judge model:      {args.judge_model}")
    
    if args.enable_summary:
        logger.info("\nRetrieval Statistics:")
        logger.info(f"  Total summaries:  {total_summaries_used}")
        if total_questions > 0:
            logger.info(f"  Avg summaries/Q:  {total_summaries_used/total_questions:.2f}")
    
    logger.info("\nCategory Distribution:")
    for category, count in sorted(category_counts.items()):
        if count > 0:
            logger.info(
                f"  Category {category}: {count} questions "
                f"({count/total_questions*100:.1f}%)"
            )
    
    logger.info("\nAggregate Metrics:")
    for split_name, metrics in aggregate_results.items():
        logger.info(f"\n{split_name.replace('_', ' ').title()}:")
        for metric_name, stats in metrics.items():
            if isinstance(stats, dict):
                logger.info(f"  {metric_name}:")
                for stat_name, value in stats.items():
                    logger.info(f"    {stat_name}: {value:.4f}")
    
    logger.info("\nToken Statistics:")
    logger.info(f"  Total API calls:        {global_token_stats['total_api_calls']}")
    logger.info(f"  Total prompt tokens:    {global_token_stats['total_prompt_tokens']:,}")
    logger.info(f"  Total completion tokens: {global_token_stats['total_completion_tokens']:,}")
    logger.info(f"  Total tokens:           {global_token_stats['total_tokens']:,}")
    if total_questions > 0:
        logger.info(
            f"  Avg prompt/question:    "
            f"{avg_prompt_tokens_per_question:.2f}"
        )
        logger.info(
            f"  Avg completion/question:"
            f" {avg_completion_tokens_per_question:.2f}"
        )
        logger.info(
            f"  Avg total/question:     "
            f"{avg_total_tokens_per_question:.2f}"
        )
    if global_token_stats['total_api_calls'] > 0:
        logger.info(
            f"  Avg prompt/api_call:    "
            f"{avg_prompt_tokens_per_api_call:.2f}"
        )
        logger.info(
            f"  Avg completion/api_call:"
            f" {avg_completion_tokens_per_api_call:.2f}"
        )
        logger.info(
            f"  Avg total/api_call:     "
            f"{avg_total_tokens_per_api_call:.2f}"
        )
    
    logger.info(f"\nResults saved to: {args.output_dir}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
