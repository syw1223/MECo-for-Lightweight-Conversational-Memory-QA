from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


_TOKEN_PATTERN = re.compile(r"\b\w+\b")


def _keyword_score(query: str, text: str) -> float:
    query_tokens = {token.lower() for token in _TOKEN_PATTERN.findall(query)}
    text_tokens = {token.lower() for token in _TOKEN_PATTERN.findall(text)}
    if not query_tokens or not text_tokens:
        return 0.0
    overlap = query_tokens & text_tokens
    return len(overlap) / len(query_tokens)


@dataclass
class ColdStoreChunk:
    chunk_id: str
    session_id: str
    turn_start: int
    turn_end: int
    time_stamp: str
    text: str
    speaker_names: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


def _sorted_session_ids(conversation_dict: Dict[str, Any]) -> List[int]:
    session_nums = set()
    for key in conversation_dict.keys():
        if key.startswith("session_") and not key.endswith("_date_time"):
            try:
                session_nums.add(int(key.split("_")[1]))
            except Exception:
                continue
    return sorted(session_nums)


def build_locomo_chunks(
    conversation_dict: Dict[str, Any],
    chunk_size: int = 4,
    stride: int = 2,
) -> List[ColdStoreChunk]:
    """Build simple sliding-window raw dialogue chunks from LoCoMo conversations.

    The `chunk_size` and `stride` parameters define the archival layout of the cold
    store. They control how many raw chunks are materialized and retained, not how many
    chunks are retrieved into a given QA prompt.
    """

    chunks: List[ColdStoreChunk] = []
    chunk_size = max(1, chunk_size)
    stride = max(1, stride)

    for session_num in _sorted_session_ids(conversation_dict):
        session_key = f"session_{session_num}"
        timestamp_key = f"{session_key}_date_time"
        raw_turns = conversation_dict.get(session_key, [])
        time_stamp = conversation_dict.get(timestamp_key, "")
        if not raw_turns:
            continue

        for start in range(0, len(raw_turns), stride):
            window_turns = raw_turns[start : start + chunk_size]
            if not window_turns:
                continue

            lines: List[str] = []
            speaker_names: List[str] = []
            for turn in window_turns:
                speaker = turn.get("speaker", "Unknown")
                text = turn.get("text", "")
                if turn.get("blip_caption"):
                    text = f"{text} (image description: {turn['blip_caption']})"
                lines.append(f"{speaker}: {text}")
                speaker_names.append(speaker)

            turn_end = start + len(window_turns) - 1
            chunks.append(
                ColdStoreChunk(
                    chunk_id=f"{session_key}_chunk_{start}_{turn_end}",
                    session_id=session_key,
                    turn_start=start,
                    turn_end=turn_end,
                    time_stamp=time_stamp,
                    text="\n".join(lines),
                    speaker_names=sorted(set(speaker_names)),
                    metadata={
                        "session_num": session_num,
                        "chunk_size": len(window_turns),
                    },
                )
            )

            if start + chunk_size >= len(raw_turns):
                break

    return chunks


class LoCoMoColdStore:
    """Minimal cold store over raw dialogue chunks.

    Current pipeline usage:
    - archival budget: implicit in how many chunks are built via `chunk_size`/`stride`
    - first-pass retrieval budget: supplied later through `retrieve(..., limit=...)`
    - verify/rollback retrieval budget: reserved for future use, not implemented here
    """

    def __init__(self, chunks: List[ColdStoreChunk], embedder: Optional[Any] = None):
        self.chunks = chunks
        self.embedder = embedder

    @classmethod
    def from_conversation(
        cls,
        conversation_dict: Dict[str, Any],
        chunk_size: int = 4,
        stride: int = 2,
        embedder: Optional[Any] = None,
    ) -> "LoCoMoColdStore":
        return cls(
            chunks=build_locomo_chunks(
                conversation_dict=conversation_dict,
                chunk_size=chunk_size,
                stride=stride,
            ),
            embedder=embedder,
        )

    def retrieve_recent(self, limit: int = 3) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []

        ranked = sorted(
            self.chunks,
            key=lambda chunk: (
                chunk.metadata.get("session_num", 0),
                chunk.turn_end,
            ),
            reverse=True,
        )
        return [{"chunk": chunk, "score": 1.0} for chunk in ranked[:limit]]

    def retrieve(
        self,
        query: str,
        limit: int = 5,
        mode: str = "keyword",
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []

        scored_results: List[Dict[str, Any]] = []
        for chunk in self.chunks:
            if mode == "embedding" and self.embedder is not None:
                # Placeholder path for future embedding-based cold retrieval.
                score = _keyword_score(query, chunk.text)
            else:
                score = _keyword_score(query, chunk.text)
            if score <= 0:
                continue
            scored_results.append({"chunk": chunk, "score": score})

        scored_results.sort(key=lambda item: item["score"], reverse=True)
        return scored_results[:limit]
