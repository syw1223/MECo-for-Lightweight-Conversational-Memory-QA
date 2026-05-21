from __future__ import annotations

import copy
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]
LOCOMO_DIR = ROOT_DIR / "experiments" / "locomo"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(LOCOMO_DIR) not in sys.path:
    sys.path.insert(0, str(LOCOMO_DIR))

from experiments.locomo.compiler import CompiledEvidencePack
from experiments.locomo.evidence_schema import EvidenceItem


_TOKEN_PATTERN = re.compile(r"\b\w+\b")

BASE_SYSTEM_PROMPT = """You are a careful memory QA assistant.

Answer the question using only the provided evidence.
Be faithful to the evidence, but do not be overly conservative.
When multiple evidence pieces are consistent, you may combine them.
When evidence conflicts, prefer the most recent or explicitly updated information.
Only say "Not enough evidence" when the provided evidence truly does not support a reasonable answer.
Give a concise final answer only, unless the question explicitly asks for explanation.
"""

VERIFY_SYSTEM_PROMPT = """You are a careful verifier for memory QA answers.

Review the draft answer against the provided evidence only.
Be faithful to the evidence, but do not be overly conservative.
When multiple evidence pieces are consistent, you may combine them.
When evidence conflicts, prefer the most recent or explicitly updated information.
Only say "Not enough evidence" when the provided evidence truly does not support a reasonable answer.
Give a concise final answer only.
"""

PREFERENCE_PROMPT = """Question date: {question_date}
Question: {question}

Evidence:
{evidence_block}

Task:
This is a user preference or personal tendency question.

Use the evidence to infer the user's likely preference, tendency, or personalized choice.
The answer does not need to come from one explicit sentence.
You may combine multiple consistent clues from the evidence.

Guidelines:
1. Look for repeated likes, dislikes, habits, choices, or personal tendencies across the evidence.
2. It is acceptable to summarize a preference from multiple aligned clues.
3. Prefer giving a concrete preference-based answer instead of saying "Not enough evidence" too quickly.
4. Only say "Not enough evidence" when there is truly no meaningful clue about the user's preference.
5. Do not invent facts not supported by the evidence.
6. Do not answer with a recommendation unless the question explicitly asks for one.

Output only the final answer.
"""

TEMPORAL_PROMPT = """Question date: {question_date}
Question: {question}

Evidence:
{evidence_block}

Task:
This is a temporal reasoning question.

First identify the relevant events and their time anchors in the evidence.
Then determine the required temporal relation, order, or interval before answering.

Guidelines:
1. Pay attention to explicit dates, relative times, event order, and temporal expressions.
2. Resolve the question by first locating the key time anchors, then comparing them.
3. When multiple time clues are available, combine them instead of ignoring them.
4. If the evidence supports a clear or reasonably implied temporal answer, give that answer rather than refusing.
5. Only say "Not enough evidence" when the temporal relation truly cannot be determined from the evidence.
6. If there is conflicting temporal information, prefer the most recent or explicitly corrected information.

Output only the final answer.
"""

KNOWLEDGE_UPDATE_PROMPT = """Question date: {question_date}
Question: {question}

Evidence:
{evidence_block}

Task:
This is a knowledge update question.

The evidence may contain older information and newer updated information.
Your goal is to answer with the currently valid or updated information.

Guidelines:
1. Check whether the evidence contains an update, correction, replacement, or change.
2. If old and new information conflict, prefer the newer or explicitly updated information.
3. Older information may still appear in the evidence, but do not use it as the final answer if it has been superseded.
4. Use the most current supported answer.
5. Only say "Not enough evidence" when no current answer can be determined from the evidence.
6. Keep the answer concise and directly responsive to the question.

Output only the final answer.
"""

RELATION_HOP_PROMPT = """Question date: {question_date}
Question: {question}

Evidence:
{evidence_block}

Task:
This is a multi-step memory reasoning question.

Combine the relevant evidence across sessions carefully before answering.

Guidelines:
1. Use only the evidence below.
2. Combine evidence across sessions carefully.
3. Do not double count repeated mentions of the same event or item.
4. If arithmetic is needed, use only explicitly supported quantities.
5. Do not default to "Not enough evidence". Use it only when the evidence truly lacks enough information to support a reasonable answer.
6. Do not invent facts not supported by the evidence.

Output only the final answer.
"""

DIRECT_PROMPT = """Question date: {question_date}
Question: {question}

Evidence:
{evidence_block}

Task:
Answer the question using the evidence below.

Guidelines:
1. Use only the evidence below.
2. Prefer the most specific supported answer.
3. When multiple evidence pieces are consistent, you may combine them.
4. If evidence conflicts, prefer the most recent or explicitly updated information.
5. Do not default to "Not enough evidence". Use it only when the evidence truly lacks enough information to support a reasonable answer.
6. Do not invent facts not supported by the evidence.

Output only the final answer.
"""

ABSTENTION_PROMPT = """Question date: {question_date}
Question: {question}

Evidence:
{evidence_block}

Task:
This question may be unanswerable from the provided evidence.

Guidelines:
1. Use only the evidence below.
2. If the evidence supports a reasonable answer, give it.
3. If the evidence truly does not support a reasonable answer, say "Not enough evidence".
4. Do not guess or invent missing facts.
5. Keep the answer concise and directly responsive to the question.

Output only the final answer.
"""


def _truncate_to_token_limit(text: str, max_tokens: int) -> str:
    compact = " ".join(str(text).split())
    if max_tokens <= 0:
        return compact

    tokens = compact.split()
    if len(tokens) <= max_tokens:
        return compact
    return " ".join(tokens[:max_tokens]).rstrip() + " ..."


def serialize_evidence_for_prompt(item: EvidenceItem, *, max_item_tokens: int) -> str:
    prompt_text = str(item.metadata.get("prompt_text", "")).strip()
    if prompt_text:
        return prompt_text

    timestamp = item.time_stamp or ""
    session = item.session_id or ""
    body = _truncate_to_token_limit(item.content, max_item_tokens)
    parts = []
    if timestamp:
        parts.append(f"time={timestamp}")
    if session:
        parts.append(f"session={session}")
    parts.append(f"text={body}")
    return " ".join(parts)


def prepare_evidence_for_compiler(
    evidence_items: List[EvidenceItem],
    *,
    max_item_tokens: int,
) -> List[EvidenceItem]:
    prepared: List[EvidenceItem] = []
    for item in evidence_items:
        cloned = copy.deepcopy(item)
        prompt_text = serialize_evidence_for_prompt(cloned, max_item_tokens=max_item_tokens)
        cloned.metadata = dict(cloned.metadata)
        cloned.metadata["original_content"] = cloned.content
        cloned.metadata["prompt_text"] = prompt_text
        cloned.metadata["prompt_token_length"] = estimate_prompt_tokens(prompt_text)
        cloned.content = prompt_text
        prepared.append(cloned)
    return prepared


def estimate_prompt_tokens(text: str) -> int:
    return max(1, len(_TOKEN_PATTERN.findall(text)))


def _format_evidence_item(item: EvidenceItem, rank: int) -> str:
    prompt_text = str(item.metadata.get("prompt_text", "")).strip() or item.content
    return f"[{rank}] {prompt_text}"


def get_longmemeval_system_prompt(qa: Dict, *, verify_mode: bool = False) -> str:
    if verify_mode:
        return VERIFY_SYSTEM_PROMPT
    return BASE_SYSTEM_PROMPT


def _question_date_text(qa: Dict) -> str:
    return str(qa.get("question_date", "") or "")


def _build_qa_prompt(qa: Dict, evidence_block: str) -> str:
    hint = qa.get("question_type_hint", "direct")
    prompt_kwargs = {
        "question_date": _question_date_text(qa),
        "question": qa["question"],
        "evidence_block": evidence_block,
    }
    if hint == "abstention":
        return ABSTENTION_PROMPT.format(**prompt_kwargs)
    if hint == "preference":
        return PREFERENCE_PROMPT.format(**prompt_kwargs)
    if hint == "temporal":
        return TEMPORAL_PROMPT.format(**prompt_kwargs)
    if hint == "update":
        return KNOWLEDGE_UPDATE_PROMPT.format(**prompt_kwargs)
    if hint == "relation-hop":
        return RELATION_HOP_PROMPT.format(**prompt_kwargs)
    return DIRECT_PROMPT.format(**prompt_kwargs)


def build_longmemeval_prompt_from_pack(
    qa: Dict,
    compiled_pack: CompiledEvidencePack,
    *,
    max_items: int = 20,
) -> str:
    evidence_lines = [
        _format_evidence_item(item, rank)
        for rank, item in enumerate(compiled_pack.evidence_items[:max_items], start=1)
    ]
    evidence_block = "\n".join(evidence_lines) if evidence_lines else "No evidence."
    return _build_qa_prompt(qa, evidence_block)


def build_longmemeval_messages_from_pack(
    qa: Dict,
    compiled_pack: CompiledEvidencePack,
    *,
    max_items: int = 20,
) -> Tuple[str, str]:
    return (
        get_longmemeval_system_prompt(qa),
        build_longmemeval_prompt_from_pack(qa, compiled_pack, max_items=max_items),
    )


def build_verify_prompt_from_pack(
    qa: Dict,
    compiled_pack: CompiledEvidencePack,
    draft_answer: str,
    *,
    max_items: int = 20,
    repair_focus: List[str] | None = None,
) -> Tuple[str, str]:
    evidence_lines = [
        _format_evidence_item(item, rank)
        for rank, item in enumerate(compiled_pack.evidence_items[:max_items], start=1)
    ]
    evidence_block = "\n".join(evidence_lines) if evidence_lines else "No evidence."
    focus_lines = ""
    if repair_focus:
        formatted = "\n".join(f"- {line}" for line in repair_focus if str(line).strip())
        if formatted:
            focus_lines = f"\nRepair focus:\n{formatted}\n"
    user_prompt = (
        f"Question date: {_question_date_text(qa)}\n"
        f"Question: {qa['question']}\n\n"
        f"Draft answer: {draft_answer}\n\n"
        f"Evidence:\n{evidence_block}\n\n"
        f"{focus_lines}"
        "Task:\n"
        "Review the draft answer against the evidence below.\n\n"
        "Guidelines:\n"
        "1. If the draft answer is unsupported, replace it with a better supported answer.\n"
        "2. Be faithful to the evidence, but do not be overly conservative.\n"
        "3. When multiple evidence pieces are consistent, you may combine them.\n"
        "4. If evidence conflicts, prefer the most recent or explicitly updated information.\n"
        "5. Do not default to \"Not enough evidence\". Use it only when the evidence truly lacks enough information to support a reasonable answer.\n"
        "6. Output only the final answer.\n\n"
        "Final answer:"
    )
    return get_longmemeval_system_prompt(qa, verify_mode=True), user_prompt
