from __future__ import annotations

from dataclasses import dataclass, field
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parents[2]
LOCOMO_DIR = ROOT_DIR / "experiments" / "locomo"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(LOCOMO_DIR) not in sys.path:
    sys.path.insert(0, str(LOCOMO_DIR))

from experiments.locomo.evidence_schema import EvidenceItem


_TOKEN_PATTERN = re.compile(r"\b\w+\b")


def _keyword_score(query: str, text: str) -> float:
    query_tokens = {token.lower() for token in _TOKEN_PATTERN.findall(query)}
    text_tokens = {token.lower() for token in _TOKEN_PATTERN.findall(text)}
    if not query_tokens or not text_tokens:
        return 0.0
    overlap = query_tokens & text_tokens
    return len(overlap) / max(1, len(query_tokens))


def _session_to_text(
    session: List[Dict[str, Any]],
    timestamp: str,
    *,
    start_turn: int = 0,
    end_turn: int | None = None,
) -> str:
    lines: List[str] = []
    sliced = session[start_turn:end_turn]
    for offset, turn in enumerate(sliced, start=start_turn):
        role = str(turn.get("role", "unknown"))
        content = str(turn.get("content", "")).strip()
        if not content:
            continue
        lines.append(f"[{timestamp}] turn={offset} role={role}: {content}")
    return "\n".join(lines)


@dataclass
class ColdChunk:
    chunk_id: str
    session_id: str
    time_stamp: str
    text: str
    speaker_names: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ColdSession:
    session_id: str
    time_stamp: str
    text: str
    speaker_names: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    chunks: List[ColdChunk] = field(default_factory=list)


class LongMemEvalColdStore:
    def __init__(self, sessions: List[ColdSession], max_chunks_per_session: int = 2):
        self.sessions = sessions
        self.max_chunks_per_session = max(1, max_chunks_per_session)

    def retrieve_recent_sessions(self, query: str, limit: int = 3) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        recent_sessions = sorted(
            self.sessions,
            key=lambda session: session.metadata.get("session_index", -1),
            reverse=True,
        )[:limit]

        chunk_results: List[Dict[str, Any]] = []
        for session_rank, session in enumerate(recent_sessions):
            ranked_chunks = self._rank_chunks(
                session.chunks,
                query=query,
                per_session_limit=self.max_chunks_per_session,
                recency_bias=1.0 - (0.05 * session_rank),
            )
            chunk_results.extend(ranked_chunks)

        chunk_results.sort(key=lambda item: item["score"], reverse=True)
        return chunk_results[: max(limit, self.max_chunks_per_session)]

    def retrieve_cold_sessions(
        self,
        query: str,
        limit: int = 5,
        mode: str = "keyword",
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []

        scored_sessions: List[Dict[str, Any]] = []
        for session in self.sessions:
            score = _keyword_score(query, session.text) if mode == "keyword" else _keyword_score(query, session.text)
            if score <= 0:
                continue
            scored_sessions.append({"session": session, "score": score})

        scored_sessions.sort(key=lambda item: item["score"], reverse=True)
        top_sessions = scored_sessions[:limit]

        chunk_results: List[Dict[str, Any]] = []
        for session_result in top_sessions:
            session = session_result["session"]
            ranked_chunks = self._rank_chunks(
                session.chunks,
                query=query,
                per_session_limit=self.max_chunks_per_session,
                recency_bias=0.0,
            )
            for chunk_result in ranked_chunks:
                chunk_result["score"] += 0.15 * float(session_result["score"])
            chunk_results.extend(ranked_chunks)

        chunk_results.sort(key=lambda item: item["score"], reverse=True)
        return chunk_results[: max(limit, self.max_chunks_per_session)]

    def _rank_chunks(
        self,
        chunks: List[ColdChunk],
        *,
        query: str,
        per_session_limit: int,
        recency_bias: float,
    ) -> List[Dict[str, Any]]:
        ranked: List[Dict[str, Any]] = []
        for chunk in chunks:
            keyword_score = _keyword_score(query, chunk.text)
            structural_bonus = 0.1 if chunk.metadata.get("chunk_index", 0) == 0 else 0.0
            score = keyword_score + structural_bonus + recency_bias
            ranked.append({"chunk": chunk, "score": score})

        ranked.sort(key=lambda item: item["score"], reverse=True)
        return ranked[: max(1, per_session_limit)]


def convert_session_to_evidence(session_result: Dict[str, Any], source: str) -> EvidenceItem:
    chunk = session_result.get("chunk")
    if chunk is not None:
        speaker_name = chunk.speaker_names[0] if len(chunk.speaker_names) == 1 else None
        metadata = dict(chunk.metadata)
        metadata["chunked"] = True
        return EvidenceItem(
            evidence_id=chunk.chunk_id,
            source=source,
            content=chunk.text,
            score=float(session_result.get("score", 0.0)),
            speaker_name=speaker_name,
            time_stamp=chunk.time_stamp,
            session_id=chunk.session_id,
            kind="raw_context_chunk",
            metadata=metadata,
            payload={"memory": chunk.text, "time_stamp": chunk.time_stamp},
        )

    session = session_result["session"]
    speaker_name = session.speaker_names[0] if len(session.speaker_names) == 1 else None
    return EvidenceItem(
        evidence_id=session.session_id,
        source=source,
        content=session.text,
        score=float(session_result.get("score", 0.0)),
        speaker_name=speaker_name,
        time_stamp=session.time_stamp,
        session_id=session.session_id,
        kind="raw_context",
        metadata=dict(session.metadata),
        payload={"memory": session.text, "time_stamp": session.time_stamp},
    )


def build_longmemeval_session_store(
    sample: Dict[str, Any],
    *,
    chunk_turn_window: int = 8,
    chunk_turn_stride: int = 4,
    max_chunks_per_session: int = 2,
) -> LongMemEvalColdStore:
    sessions = sample["conversation"]["sessions"]
    session_dates = sample["conversation"]["session_dates"]
    store_rows: List[ColdSession] = []

    for session_idx, (session, timestamp) in enumerate(zip(sessions, session_dates), start=1):
        speaker_names = sorted(
            {
                str(turn.get("role", "unknown"))
                for turn in session
                if str(turn.get("role", "")).strip()
            }
        )
        session_id = f"session_{session_idx}"
        chunks = _build_session_chunks(
            session=session,
            timestamp=str(timestamp),
            session_id=session_id,
            session_index=session_idx,
            speaker_names=speaker_names,
            chunk_turn_window=chunk_turn_window,
            chunk_turn_stride=chunk_turn_stride,
        )
        store_rows.append(
            ColdSession(
                session_id=session_id,
                time_stamp=str(timestamp),
                text=_session_to_text(session, str(timestamp)),
                speaker_names=speaker_names,
                metadata={
                    "session_index": session_idx,
                    "turn_count": len(session),
                },
                chunks=chunks,
            )
        )

    return LongMemEvalColdStore(store_rows, max_chunks_per_session=max_chunks_per_session)


def _build_session_chunks(
    *,
    session: List[Dict[str, Any]],
    timestamp: str,
    session_id: str,
    session_index: int,
    speaker_names: List[str],
    chunk_turn_window: int,
    chunk_turn_stride: int,
) -> List[ColdChunk]:
    window = max(1, chunk_turn_window)
    stride = max(1, chunk_turn_stride)
    chunks: List[ColdChunk] = []

    if len(session) <= window:
        chunk_text = _session_to_text(session, timestamp)
        chunks.append(
            ColdChunk(
                chunk_id=f"{session_id}_chunk_0",
                session_id=session_id,
                time_stamp=timestamp,
                text=chunk_text,
                speaker_names=list(speaker_names),
                metadata={
                    "session_index": session_index,
                    "chunk_index": 0,
                    "turn_start": 0,
                    "turn_end": max(0, len(session) - 1),
                    "turn_count": len(session),
                },
            )
        )
        return chunks

    chunk_index = 0
    last_start = max(0, len(session) - window)
    starts = list(range(0, last_start + 1, stride))
    if starts[-1] != last_start:
        starts.append(last_start)

    for start in starts:
        end = min(len(session), start + window)
        chunk_text = _session_to_text(session, timestamp, start_turn=start, end_turn=end)
        if not chunk_text:
            continue
        chunks.append(
            ColdChunk(
                chunk_id=f"{session_id}_chunk_{chunk_index}",
                session_id=session_id,
                time_stamp=timestamp,
                text=chunk_text,
                speaker_names=list(speaker_names),
                metadata={
                    "session_index": session_index,
                    "chunk_index": chunk_index,
                    "turn_start": start,
                    "turn_end": end - 1,
                    "turn_count": end - start,
                },
            )
        )
        chunk_index += 1

    return chunks
