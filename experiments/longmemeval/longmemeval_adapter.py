from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parents[2]
LOCOMO_DIR = ROOT_DIR / "experiments" / "locomo"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(LOCOMO_DIR) not in sys.path:
    sys.path.insert(0, str(LOCOMO_DIR))

from experiments.locomo.evidence_schema import EvidenceItem
from experiments.longmemeval.longmemeval_cold_store import (
    LongMemEvalColdStore,
    build_longmemeval_session_store,
    convert_session_to_evidence,
)


def infer_longmemeval_question_type(question_type: str, question_id: str) -> str:
    if "abs" in question_id:
        return "abstention"
    mapping = {
        "temporal-reasoning": "temporal",
        "single-session-preference": "preference",
        "single-session-user": "direct",
        "single-session-assistant": "direct",
        "multi-session": "relation-hop",
        "knowledge-update": "update",
    }
    return mapping.get(question_type, "direct")


def parse_longmemeval_dataset(dataset_path: str | Path) -> List[Dict[str, Any]]:
    path = Path(dataset_path).expanduser().resolve()
    with open(path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    samples: List[Dict[str, Any]] = []
    for item in raw_data:
        samples.append(
            {
                "sample_id": item["question_id"],
                "conversation": {
                    "sessions": copy.deepcopy(item["haystack_sessions"]),
                    "session_dates": list(item["haystack_dates"]),
                },
                "qa": [
                    {
                        "question": item["question"],
                        "answer": item["answer"],
                        "question_type": item["question_type"],
                        "question_type_hint": infer_longmemeval_question_type(
                            item["question_type"], item["question_id"]
                        ),
                        "question_id": item["question_id"],
                        "question_date": item["question_date"],
                        "answer_session_ids": item.get("answer_session_ids"),
                        "is_abstention": "abs" in item["question_id"],
                    }
                ],
                "raw_item": item,
            }
        )
    return samples


def select_longmemeval_samples(
    samples: List[Dict[str, Any]],
    *,
    sample_limit: int = 0,
    question_ids: Optional[List[str]] = None,
    num_shards: int = 1,
    shard_index: int = 0,
) -> List[Dict[str, Any]]:
    selected = samples
    if question_ids:
        id_set = set(question_ids)
        selected = [sample for sample in selected if sample["sample_id"] in id_set]
    if num_shards > 1:
        selected = [
            sample for idx, sample in enumerate(selected) if idx % num_shards == shard_index
        ]
    if sample_limit > 0:
        selected = selected[:sample_limit]
    return selected


def convert_lightmem_entry_to_evidence(entry: Dict[str, Any]) -> Optional[EvidenceItem]:
    payload = entry.get("payload", {}) or {}
    content = (
        payload.get("memory")
        or payload.get("original_memory")
        or payload.get("compressed_memory")
        or payload.get("summary")
        or ""
    )
    if not content:
        return None

    return EvidenceItem(
        evidence_id=str(entry.get("id", "lightmem")),
        source="S2_lightmem",
        content=content,
        score=float(entry.get("score", 0.0)),
        speaker_name=payload.get("speaker_name"),
        time_stamp=payload.get("time_stamp"),
        session_id=payload.get("session_id"),
        kind="summary" if payload.get("summary") else "memory",
        metadata={"origin": "lightmem_entry"},
        payload=payload,
    )


def _convert_recent_sessions_to_evidence(
    cold_store: LongMemEvalColdStore,
    question: str,
    recent_raw_limit: int,
) -> List[EvidenceItem]:
    items: List[EvidenceItem] = []
    for session_result in cold_store.retrieve_recent_sessions(question, limit=recent_raw_limit):
        items.append(convert_session_to_evidence(session_result, source="S1_recent_raw"))
    return items


def _convert_cold_sessions_to_evidence(
    cold_store: LongMemEvalColdStore,
    question: str,
    cold_store_firstpass_limit: int,
    cold_store_mode: str,
) -> List[EvidenceItem]:
    items: List[EvidenceItem] = []
    for session_result in cold_store.retrieve_cold_sessions(
        question,
        limit=cold_store_firstpass_limit,
        mode=cold_store_mode,
    ):
        items.append(convert_session_to_evidence(session_result, source="S4_cold_store"))
    return items


def retrieve_sources_longmemeval(
    *,
    sample: Dict[str, Any],
    qa: Dict[str, Any],
    entries: List[Dict[str, Any]],
    retriever,
    recent_raw_limit: int,
    cold_store_firstpass_limit: int,
    cold_store_mode: str,
    total_limit: int,
    chunk_turn_window: int,
    chunk_turn_stride: int,
    max_chunks_per_session: int,
) -> Dict[str, List[EvidenceItem]]:
    question = qa["question"]
    cold_store = build_longmemeval_session_store(
        sample,
        chunk_turn_window=chunk_turn_window,
        chunk_turn_stride=chunk_turn_stride,
        max_chunks_per_session=max_chunks_per_session,
    )
    source_results: Dict[str, List[EvidenceItem]] = {
        "S1_recent_raw": _convert_recent_sessions_to_evidence(
            cold_store,
            question,
            recent_raw_limit,
        ),
        "S2_lightmem": [],
        "S4_cold_store": _convert_cold_sessions_to_evidence(
            cold_store,
            question,
            cold_store_firstpass_limit,
            cold_store_mode,
        ),
    }

    if entries:
        retrieved_entries = retriever.retrieve(entries, question, limit=total_limit)
        for entry in retrieved_entries:
            evidence = convert_lightmem_entry_to_evidence(entry)
            if evidence is not None:
                source_results["S2_lightmem"].append(evidence)

    return source_results
