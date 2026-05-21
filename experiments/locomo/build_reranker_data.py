from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from typing import Any, Dict, Iterable, List, Optional
from openai import OpenAI

from compiler import infer_question_type_hint
from search_locomo import (
    DEFAULT_CONFLICT_PENALTY,
    DEFAULT_CONSISTENCY_SCORE_WEIGHT,
    DEFAULT_COLD_STORE_CHUNK_SIZE,
    DEFAULT_COLD_STORE_STRIDE,
    DEFAULT_DATA_PATH,
    DEFAULT_EMBEDDING_MODEL_PATH,
    DEFAULT_QDRANT_DIR,
    DEFAULT_RECENT_RAW_LIMIT,
    DEFAULT_SOURCE_PRIORS,
    QdrantEntryLoader,
    TextEmbedderHuggingface,
    VectorRetriever,
    BaseTextEmbedderConfig,
    _compute_default_fusion_limit,
    build_candidate_pool,
    parse_locomo_dataset,
    resolve_huggingface_device,
    retrieve_sources,
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_LOCAL_DATASET = os.path.join(PROJECT_ROOT, "data", "locomo10.json")
DEFAULT_LOCAL_QDRANT = os.path.join(PROJECT_ROOT, "experiments", "locomo", "qdrant_post_update")
DEFAULT_LOCAL_EMBEDDING_MODEL = os.path.join(PROJECT_ROOT, "models", "all-MiniLM-L6-v2")

logger = logging.getLogger(__name__)


_TOKEN_PATTERN = re.compile(r"\b\w+\b")
_SPLIT_ANSWER_PATTERN = re.compile(r"\s*(?:;|/|\bor\b|\band\b|,)\s*", re.IGNORECASE)
_GENERIC_NEGATIVE_PATTERN = re.compile(
    r"\b(no information|not mentioned|unknown|unclear|no evidence)\b",
    re.IGNORECASE,
)
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "because", "before", "both", "by",
    "did", "do", "does", "for", "from", "had", "has", "have", "how", "if", "in",
    "into", "is", "it", "its", "of", "on", "or", "she", "he", "her", "his", "their",
    "the", "them", "they", "this", "that", "to", "was", "were", "what", "when", "where",
    "which", "who", "why", "with", "would", "likely", "after", "during", "together",
}
_BOOLEAN_ANSWERS = {
    "yes", "no", "likely yes", "likely no", "probably yes", "probably no",
}
_TEMPORAL_CUE_PATTERN = re.compile(
    r"\b(\d{4}|\d{1,2}\s+\w+\s+\d{4}|january|february|march|april|may|june|july|august|"
    r"september|october|november|december|monday|tuesday|wednesday|thursday|friday|"
    r"saturday|sunday|before|after|earlier|later|last|next|week|month|year)\b",
    re.IGNORECASE,
)
_SUPPORT_JUDGE_PROMPT = """
You are labeling whether a candidate evidence passage is one of the supporting evidence pieces needed to answer a conversational memory QA question.

Question type: {question_type}
Question: {question}
Reference answer: {answer}
Candidate evidence:
{candidate}

Return JSON with:
- "label": one of ["positive", "negative", "ambiguous"]
- "support_mode": one of ["single_evidence", "multi_evidence"]
- "reason": short string

Label "positive" if this evidence is one of the useful support pieces for the answer, even if it does not literally repeat the answer text.
Label "negative" if it is topically related but not actually useful support.
Label "ambiguous" if you cannot tell reliably.
"""


def _tokenize(text: str) -> List[str]:
    return [token.lower() for token in _TOKEN_PATTERN.findall(str(text))]


def _informative_tokens(text: str) -> List[str]:
    return [
        token for token in _tokenize(text)
        if len(token) > 1 and token not in _STOPWORDS
    ]


def _normalize_text(text: str) -> str:
    return " ".join(_tokenize(text))


def _answer_aliases(answer: str) -> List[str]:
    answer = str(answer)
    aliases: List[str] = []
    normalized_full = _normalize_text(answer)
    if normalized_full:
        aliases.append(normalized_full)
    for part in _SPLIT_ANSWER_PATTERN.split(answer.strip()):
        normalized = _normalize_text(part)
        if normalized and normalized not in aliases:
            aliases.append(normalized)
    return aliases


def _is_ambiguous_answer(answer: str) -> bool:
    answer = str(answer)
    normalized = _normalize_text(answer)
    if not normalized:
        return True
    if normalized in _BOOLEAN_ANSWERS:
        return True
    tokens = _informative_tokens(answer)
    return len(tokens) < 2


def _question_overlap(question: str, content: str) -> float:
    q_tokens = set(_informative_tokens(str(question)))
    if not q_tokens:
        return 0.0
    c_tokens = set(_informative_tokens(content))
    return len(q_tokens & c_tokens) / len(q_tokens)


def _answer_overlap(answer: str, content: str) -> float:
    a_tokens = set(_informative_tokens(str(answer)))
    if not a_tokens:
        return 0.0
    c_tokens = set(_informative_tokens(content))
    return len(a_tokens & c_tokens) / len(a_tokens)


def _answer_exact_match(answer: str, content: str) -> bool:
    answer = str(answer)
    normalized_content = _normalize_text(content)
    for alias in _answer_aliases(answer):
        if len(alias) >= 4 and alias in normalized_content:
            return True
    return False


def _build_support_features(question: str, answer: str, content: str) -> Dict[str, Any]:
    return {
        "question_overlap": _question_overlap(question, content),
        "answer_overlap": _answer_overlap(answer, content),
        "exact_answer_match": _answer_exact_match(answer, content),
        "contains_generic_negative": bool(_GENERIC_NEGATIVE_PATTERN.search(content)),
        "has_temporal_cue": bool(_TEMPORAL_CUE_PATTERN.search(content)),
    }


def _support_mode_for_type(question_type_hint: str) -> str:
    if question_type_hint in {"commonality", "relation-hop"}:
        return "multi_evidence"
    return "single_evidence"


def _label_candidate_by_heuristic(
    question_type_hint: str,
    question: str,
    answer: str,
    content: str,
) -> tuple[str, str, Dict[str, Any], str]:
    features = _build_support_features(question, answer, content)
    if features["contains_generic_negative"]:
        return "negative", "generic_negative", features, _support_mode_for_type(question_type_hint)

    support_mode = _support_mode_for_type(question_type_hint)
    question_overlap = features["question_overlap"]
    answer_overlap = features["answer_overlap"]
    exact_match = features["exact_answer_match"]
    has_temporal_cue = features["has_temporal_cue"]

    if question_type_hint == "temporal":
        if question_overlap >= 0.20 and (exact_match or answer_overlap >= 0.20):
            return "positive", "temporal_answer_overlap", features, support_mode
        if question_overlap >= 0.22 and has_temporal_cue:
            return "positive", "temporal_event_time_support", features, support_mode
        if question_overlap >= 0.15 and has_temporal_cue:
            return "ambiguous", "temporal_partial_support", features, support_mode
        return "negative", "temporal_low_support", features, support_mode

    if question_type_hint in {"preference", "direct"}:
        if exact_match and question_overlap >= 0.10:
            return "positive", "direct_exact_match", features, support_mode
        if question_overlap >= 0.22 and answer_overlap >= 0.18:
            return "positive", "direct_semantic_support", features, support_mode
        if question_overlap >= 0.28:
            return "ambiguous", "direct_topical_support", features, support_mode
        return "negative", "direct_low_support", features, support_mode

    if question_type_hint in {"commonality", "relation-hop"}:
        if question_overlap >= 0.16 and (exact_match or answer_overlap >= 0.10):
            return "positive", "multihop_partial_support", features, support_mode
        if question_overlap >= 0.22:
            return "ambiguous", "multihop_topical_support", features, support_mode
        return "negative", "multihop_low_support", features, support_mode

    if exact_match and question_overlap >= 0.10:
        return "positive", "fallback_exact_match", features, support_mode
    if question_overlap >= 0.20 and answer_overlap >= 0.15:
        return "positive", "fallback_semantic_support", features, support_mode
    if question_overlap >= 0.20:
        return "ambiguous", "fallback_topical_support", features, support_mode
    return "negative", "fallback_low_support", features, support_mode


def _is_hard_negative_candidate(
    question_type_hint: str,
    question: str,
    answer: str,
    content: str,
    *,
    current_label: str,
) -> tuple[bool, str, Dict[str, Any], str]:
    features = _build_support_features(question, answer, content)
    if current_label == "positive":
        return False, "positive", features, _support_mode_for_type(question_type_hint)
    if features["contains_generic_negative"]:
        return False, "generic_negative", features, _support_mode_for_type(question_type_hint)
    if features["question_overlap"] < 0.12:
        return False, "low_question_overlap", features, _support_mode_for_type(question_type_hint)
    if features["exact_answer_match"] or features["answer_overlap"] >= 0.35:
        return False, "answer_too_close", features, _support_mode_for_type(question_type_hint)
    return True, "topical_hard_negative", features, _support_mode_for_type(question_type_hint)


def _resolve_ambiguous_with_judge(
    client: OpenAI,
    *,
    model_name: str,
    question_type_hint: str,
    question: str,
    answer: str,
    content: str,
) -> tuple[str, str, str]:
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": _SUPPORT_JUDGE_PROMPT.format(
                    question_type=question_type_hint,
                    question=question,
                    answer=answer,
                    candidate=content,
                ),
            }
        ],
        response_format={"type": "json_object"},
        temperature=0.0,
    )
    payload = json.loads(response.choices[0].message.content)
    label = str(payload.get("label", "ambiguous")).strip().lower()
    support_mode = str(payload.get("support_mode", _support_mode_for_type(question_type_hint))).strip()
    reason = str(payload.get("reason", "judge_resolver")).strip()
    if label not in {"positive", "negative", "ambiguous"}:
        label = "ambiguous"
    if support_mode not in {"single_evidence", "multi_evidence"}:
        support_mode = _support_mode_for_type(question_type_hint)
    return label, reason, support_mode


def _resolve_ambiguous_with_judge_safe(
    client: OpenAI,
    *,
    model_name: str,
    question_type_hint: str,
    question: str,
    answer: str,
    content: str,
    max_retries: int,
    retry_delay_seconds: float,
) -> tuple[str, str, str, bool]:
    attempts = max(1, int(max_retries) + 1)
    last_error = "judge_unavailable"
    for attempt in range(attempts):
        try:
            label, reason, support_mode = _resolve_ambiguous_with_judge(
                client,
                model_name=model_name,
                question_type_hint=question_type_hint,
                question=question,
                answer=answer,
                content=content,
            )
            return label, reason, support_mode, True
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < attempts:
                time.sleep(max(0.0, float(retry_delay_seconds)))
            else:
                logger.warning(
                    "Support judge failed after %s attempts for question_type=%s: %s",
                    attempts,
                    question_type_hint,
                    last_error,
                )
    return "ambiguous", f"judge_error:{last_error}", _support_mode_for_type(question_type_hint), False


def _find_sample(samples: Iterable[Dict[str, Any]], sample_id: str) -> Optional[Dict[str, Any]]:
    for sample in samples:
        if sample["sample_id"] == sample_id:
            return sample
    return None


def _load_sample_result(results_dir: str, sample_id: str) -> Dict[str, Any]:
    path = os.path.join(results_dir, f"sample_{sample_id}.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_embedder(model_path: str) -> TextEmbedderHuggingface:
    hf_device = resolve_huggingface_device()
    embedder_cfg = BaseTextEmbedderConfig(
        model=model_path,
        embedding_dims=384,
        model_kwargs={"device": hf_device},
    )
    return TextEmbedderHuggingface(embedder_cfg)


def export_reranker_data(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.output_dir, exist_ok=True)

    fusion_limit = _compute_default_fusion_limit(
        retrieval_mode="combined",
        limit_per_speaker=60,
        total_limit=60,
        enable_summary=False,
        summary_limit=0,
        recent_raw_limit=args.recent_raw_limit,
        cold_store_firstpass_limit=args.cold_store_firstpass_limit,
        fusion_limit=0,
    )

    samples = parse_locomo_dataset(args.dataset)
    sample_ids = args.sample_ids or [path[len("sample_"):-len(".json")] for path in os.listdir(args.results_dir) if path.startswith("sample_") and path.endswith(".json")]
    sample_ids = sorted(set(sample_ids))

    entry_loader = QdrantEntryLoader(args.qdrant_dir)
    retriever = VectorRetriever(_build_embedder(args.embedding_model_path))

    pairs_path = os.path.join(args.output_dir, "reranker_pairs.jsonl")
    grouped_path = os.path.join(args.output_dir, "reranker_grouped.jsonl")

    total_pairs = 0
    total_positive = 0
    total_negative = 0
    total_kept_questions = 0
    total_skipped_incorrect = 0
    total_ambiguous_candidates = 0
    total_unresolved_ambiguous = 0
    heuristic_positive = 0
    heuristic_negative = 0
    judge_positive = 0
    judge_negative = 0
    judge_ambiguous = 0
    judge_errors = 0

    judge_client: Optional[OpenAI] = None
    if args.enable_support_judge:
        judge_client = OpenAI(api_key=args.support_judge_api_key, base_url=args.support_judge_base_url)

    with open(pairs_path, "w", encoding="utf-8") as pairs_f, open(grouped_path, "w", encoding="utf-8") as grouped_f:
        for sample_id in sample_ids:
            sample = _find_sample(samples, sample_id)
            if sample is None:
                continue
            sample_result = _load_sample_result(args.results_dir, sample_id)
            entries = entry_loader.load_entries(sample_id, with_vectors=True)

            for qa_idx, (qa, qa_result) in enumerate(zip(sample["qa"], sample_result["results"])):
                if int(qa_result.get("metrics", {}).get("judge_correct", 0)) != 1:
                    total_skipped_incorrect += 1
                    continue

                question = qa["question"]
                answer = qa["answer"]
                question_type_hint = infer_question_type_hint(question)

                source_results = retrieve_sources(
                    sample=sample,
                    question=question,
                    entries=entries,
                    summaries=[],
                    retriever=retriever,
                    retrieval_mode="combined",
                    limit_per_speaker=60,
                    total_limit=60,
                    enable_summary=False,
                    summary_limit=0,
                    recent_raw_limit=args.recent_raw_limit,
                    cold_store_firstpass_limit=args.cold_store_firstpass_limit,
                    cold_store_mode=args.cold_store_mode,
                    cold_store_chunk_size=args.cold_store_chunk_size,
                    cold_store_stride=args.cold_store_stride,
                    enable_shared_question_fix=False,
                    shared_probe_limit=0,
                )
                candidate_pool = build_candidate_pool(
                    source_results=source_results,
                    use_fusion=True,
                    source_prior=DEFAULT_SOURCE_PRIORS,
                    consistency_score_weight=args.consistency_score_weight,
                    conflict_penalty=args.conflict_penalty,
                    fusion_limit=fusion_limit,
                )

                positives: List[Dict[str, Any]] = []
                negatives: List[Dict[str, Any]] = []
                ambiguous_rows: List[Dict[str, Any]] = []
                shortlist = candidate_pool[: args.shortlist_size]

                for rank, item in enumerate(shortlist, start=1):
                    label, reason, features, support_mode = _label_candidate_by_heuristic(
                        question_type_hint,
                        question,
                        answer,
                        item.content,
                    )
                    if label == "positive":
                        positives.append({
                            "rank": rank,
                            "item": item,
                            "reason": reason,
                            "features": features,
                            "support_mode": support_mode,
                            "support_label_source": "heuristic",
                        })
                        heuristic_positive += 1
                        continue

                    if label == "ambiguous":
                        ambiguous_rows.append({
                            "rank": rank,
                            "item": item,
                            "reason": reason,
                            "features": features,
                            "support_mode": support_mode,
                            "support_label_source": "heuristic",
                        })
                        total_ambiguous_candidates += 1
                        continue

                    negative, negative_reason, negative_features, negative_support_mode = _is_hard_negative_candidate(
                        question_type_hint,
                        question,
                        answer,
                        item.content,
                        current_label=label,
                    )
                    if negative:
                        negatives.append({
                            "rank": rank,
                            "item": item,
                            "reason": negative_reason,
                            "features": negative_features,
                            "support_mode": negative_support_mode,
                            "support_label_source": "heuristic",
                        })
                        heuristic_negative += 1

                if judge_client is not None and ambiguous_rows:
                    resolved_ambiguous: List[Dict[str, Any]] = []
                    for row in ambiguous_rows[: args.max_ambiguous_per_question]:
                        label, reason, support_mode, ok = _resolve_ambiguous_with_judge_safe(
                            judge_client,
                            model_name=args.support_judge_model,
                            question_type_hint=question_type_hint,
                            question=question,
                            answer=answer,
                            content=row["item"].content,
                            max_retries=args.support_judge_max_retries,
                            retry_delay_seconds=args.support_judge_retry_delay_seconds,
                        )
                        updated = dict(row)
                        updated["reason"] = reason
                        updated["support_mode"] = support_mode
                        updated["support_label_source"] = "judge" if ok else "judge_error"
                        if not ok:
                            judge_errors += 1
                            resolved_ambiguous.append(updated)
                            continue
                        if label == "positive":
                            positives.append(updated)
                            judge_positive += 1
                        elif label == "negative":
                            negatives.append(updated)
                            judge_negative += 1
                        else:
                            resolved_ambiguous.append(updated)
                            judge_ambiguous += 1
                    ambiguous_rows = resolved_ambiguous + ambiguous_rows[args.max_ambiguous_per_question:]

                positives = positives[: args.max_positives_per_question]
                negatives = negatives[: max(args.max_negatives_per_question, len(positives))]
                total_unresolved_ambiguous += len(ambiguous_rows)

                if not positives or not negatives:
                    continue

                total_kept_questions += 1
                grouped_row = {
                    "sample_id": sample_id,
                    "qa_index": qa_idx,
                    "question": question,
                    "reference_answer": answer,
                    "question_type": question_type_hint,
                    "positive_count": len(positives),
                    "negative_count": len(negatives),
                    "ambiguous_count": len(ambiguous_rows),
                    "positives": [],
                    "negatives": [],
                    "ambiguous": [],
                }

                for positive_row in positives:
                    item = positive_row["item"]
                    pair = {
                        "sample_id": sample_id,
                        "qa_index": qa_idx,
                        "question": question,
                        "reference_answer": answer,
                        "label": 1,
                        "document": item.content,
                        "document_id": item.evidence_id,
                        "source": item.source,
                        "rank_in_shortlist": positive_row["rank"],
                        "question_type": question_type_hint,
                        "support_mode": positive_row["support_mode"],
                        "support_label_source": positive_row["support_label_source"],
                        "support_reason": positive_row["reason"],
                        "support_features": positive_row["features"],
                    }
                    pairs_f.write(json.dumps(pair, ensure_ascii=False) + "\n")
                    grouped_row["positives"].append(pair)
                    total_pairs += 1
                    total_positive += 1

                for negative_row in negatives:
                    item = negative_row["item"]
                    pair = {
                        "sample_id": sample_id,
                        "qa_index": qa_idx,
                        "question": question,
                        "reference_answer": answer,
                        "label": 0,
                        "document": item.content,
                        "document_id": item.evidence_id,
                        "source": item.source,
                        "rank_in_shortlist": negative_row["rank"],
                        "question_type": question_type_hint,
                        "support_mode": negative_row["support_mode"],
                        "support_label_source": negative_row["support_label_source"],
                        "support_reason": negative_row["reason"],
                        "support_features": negative_row["features"],
                    }
                    pairs_f.write(json.dumps(pair, ensure_ascii=False) + "\n")
                    grouped_row["negatives"].append(pair)
                    total_pairs += 1
                    total_negative += 1

                for ambiguous_row in ambiguous_rows:
                    grouped_row["ambiguous"].append({
                        "document": ambiguous_row["item"].content,
                        "document_id": ambiguous_row["item"].evidence_id,
                        "source": ambiguous_row["item"].source,
                        "rank_in_shortlist": ambiguous_row["rank"],
                        "question_type": question_type_hint,
                        "support_mode": ambiguous_row["support_mode"],
                        "support_label_source": ambiguous_row["support_label_source"],
                        "support_reason": ambiguous_row["reason"],
                        "support_features": ambiguous_row["features"],
                    })

                grouped_f.write(json.dumps(grouped_row, ensure_ascii=False) + "\n")

    summary = {
        "results_dir": args.results_dir,
        "dataset": args.dataset,
        "sample_ids": sample_ids,
        "shortlist_size": args.shortlist_size,
        "max_positives_per_question": args.max_positives_per_question,
        "max_negatives_per_question": args.max_negatives_per_question,
        "enable_support_judge": args.enable_support_judge,
        "total_pairs": total_pairs,
        "total_positive_pairs": total_positive,
        "total_negative_pairs": total_negative,
        "total_kept_questions": total_kept_questions,
        "total_skipped_incorrect": total_skipped_incorrect,
        "total_ambiguous_candidates": total_ambiguous_candidates,
        "total_unresolved_ambiguous": total_unresolved_ambiguous,
        "heuristic_positive": heuristic_positive,
        "heuristic_negative": heuristic_negative,
        "judge_positive": judge_positive,
        "judge_negative": judge_negative,
        "judge_ambiguous": judge_ambiguous,
        "judge_errors": judge_errors,
        "output_pairs": pairs_path,
        "output_grouped": grouped_path,
    }

    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build conservative LoCoMo reranker training pairs from successful baseline samples.")
    parser.add_argument("--dataset", type=str, default=DEFAULT_LOCAL_DATASET)
    parser.add_argument("--qdrant-dir", type=str, default=DEFAULT_LOCAL_QDRANT)
    parser.add_argument("--results-dir", type=str, required=True, help="Evaluation results dir containing sample_*.json from the strong baseline.")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--sample-ids", nargs="+", default=None)
    parser.add_argument("--embedding-model-path", type=str, default=DEFAULT_LOCAL_EMBEDDING_MODEL)
    parser.add_argument("--recent-raw-limit", type=int, default=3)
    parser.add_argument("--cold-store-firstpass-limit", type=int, default=5)
    parser.add_argument("--cold-store-mode", type=str, choices=["keyword", "embedding"], default="keyword")
    parser.add_argument("--cold-store-chunk-size", type=int, default=DEFAULT_COLD_STORE_CHUNK_SIZE)
    parser.add_argument("--cold-store-stride", type=int, default=DEFAULT_COLD_STORE_STRIDE)
    parser.add_argument("--consistency-score-weight", type=float, default=DEFAULT_CONSISTENCY_SCORE_WEIGHT)
    parser.add_argument("--conflict-penalty", type=float, default=DEFAULT_CONFLICT_PENALTY)
    parser.add_argument("--shortlist-size", type=int, default=20)
    parser.add_argument("--max-positives-per-question", type=int, default=2)
    parser.add_argument("--max-negatives-per-question", type=int, default=4)
    parser.add_argument("--enable-support-judge", action="store_true")
    parser.add_argument("--support-judge-api-key", type=str, default="")
    parser.add_argument("--support-judge-base-url", type=str, default="https://poloai.top/v1")
    parser.add_argument("--support-judge-model", type=str, default="gpt-4o-mini")
    parser.add_argument("--max-ambiguous-per-question", type=int, default=3)
    parser.add_argument("--support-judge-max-retries", type=int, default=2)
    parser.add_argument("--support-judge-retry-delay-seconds", type=float, default=1.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = export_reranker_data(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
