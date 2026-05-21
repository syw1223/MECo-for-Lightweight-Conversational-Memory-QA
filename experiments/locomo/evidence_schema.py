from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class EvidenceItem:
    """Unified evidence item shared across all retrieval sources."""

    evidence_id: str
    source: str
    content: str
    score: float = 0.0
    speaker_name: Optional[str] = None
    time_stamp: Optional[str] = None
    session_id: Optional[str] = None
    kind: str = "memory"
    source_prior: float = 1.0
    consistency_score: float = 0.0
    conflict_penalty: float = 0.0
    fused_score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "source": self.source,
            "content": self.content,
            "score": self.score,
            "speaker_name": self.speaker_name,
            "time_stamp": self.time_stamp,
            "session_id": self.session_id,
            "kind": self.kind,
            "source_prior": self.source_prior,
            "consistency_score": self.consistency_score,
            "conflict_penalty": self.conflict_penalty,
            "fused_score": self.fused_score,
            "metadata": dict(self.metadata),
            "payload": dict(self.payload),
        }
