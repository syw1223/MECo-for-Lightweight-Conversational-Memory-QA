from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence

from sentence_transformers.cross_encoder import CrossEncoder
from sentence_transformers.cross_encoder.evaluation import CEBinaryClassificationEvaluator
from sentence_transformers.readers import InputExample
from torch.utils.data import DataLoader


@dataclass
class PairRow:
    sample_id: str
    qa_index: int
    question: str
    document: str
    label: int
    question_type: str
    support_mode: str
    support_label_source: str

    @property
    def group_id(self) -> str:
        return f"{self.sample_id}::{self.qa_index}"


def _load_pairs(path: str) -> List[PairRow]:
    rows: List[PairRow] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            payload = json.loads(line)
            rows.append(
                PairRow(
                    sample_id=str(payload["sample_id"]),
                    qa_index=int(payload["qa_index"]),
                    question=str(payload["question"]),
                    document=str(payload["document"]),
                    label=int(payload["label"]),
                    question_type=str(payload.get("question_type", "unknown")),
                    support_mode=str(payload.get("support_mode", "single_evidence")),
                    support_label_source=str(payload.get("support_label_source", "unknown")),
                )
            )
    return rows


def _group_rows(rows: Sequence[PairRow]) -> Dict[str, List[PairRow]]:
    grouped: Dict[str, List[PairRow]] = {}
    for row in rows:
        grouped.setdefault(row.group_id, []).append(row)
    return grouped


def _split_groups(
    grouped_rows: Dict[str, List[PairRow]],
    *,
    dev_ratio: float,
    seed: int,
) -> tuple[List[PairRow], List[PairRow], List[str], List[str]]:
    group_ids = list(grouped_rows.keys())
    rng = random.Random(seed)
    rng.shuffle(group_ids)

    if not group_ids:
        return [], [], [], []

    dev_group_count = max(1, int(round(len(group_ids) * dev_ratio)))
    if dev_group_count >= len(group_ids):
        dev_group_count = max(1, len(group_ids) - 1)

    dev_group_ids = group_ids[:dev_group_count]
    train_group_ids = group_ids[dev_group_count:]
    if not train_group_ids:
        train_group_ids = dev_group_ids[:1]
        dev_group_ids = dev_group_ids[1:]

    train_rows = [row for gid in train_group_ids for row in grouped_rows[gid]]
    dev_rows = [row for gid in dev_group_ids for row in grouped_rows[gid]]
    return train_rows, dev_rows, train_group_ids, dev_group_ids


def _to_input_examples(rows: Iterable[PairRow]) -> List[InputExample]:
    return [
        InputExample(texts=[row.question, row.document], label=float(row.label))
        for row in rows
    ]


def _count_by_question_type(rows: Sequence[PairRow]) -> Dict[str, Dict[str, int]]:
    counts: Dict[str, Dict[str, int]] = {}
    for row in rows:
        bucket = counts.setdefault(row.question_type, {"positive": 0, "negative": 0})
        if row.label == 1:
            bucket["positive"] += 1
        else:
            bucket["negative"] += 1
    return counts


def _count_by_source(rows: Sequence[PairRow]) -> Dict[str, int]:
    counts = Counter(row.support_label_source for row in rows)
    return dict(counts)


def train_reranker(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.output_dir, exist_ok=True)

    rows = _load_pairs(args.pairs_path)
    if len(rows) < 2:
        raise ValueError(f"Not enough training pairs in {args.pairs_path}")

    grouped_rows = _group_rows(rows)
    train_rows, dev_rows, train_group_ids, dev_group_ids = _split_groups(
        grouped_rows,
        dev_ratio=args.dev_ratio,
        seed=args.seed,
    )
    if not train_rows or not dev_rows:
        raise ValueError(
            "Train/dev split is empty. Increase dataset size or adjust --dev-ratio."
        )

    train_examples = _to_input_examples(train_rows)
    dev_examples = _to_input_examples(dev_rows)

    model = CrossEncoder(args.base_model_path, num_labels=1, device=args.device)
    train_dataloader = DataLoader(
        train_examples,
        shuffle=True,
        batch_size=max(1, args.batch_size),
    )
    evaluator = CEBinaryClassificationEvaluator.from_input_examples(
        dev_examples,
        name="locomo-dev",
    )

    warmup_steps = int(len(train_dataloader) * max(1, args.epochs) * args.warmup_ratio)
    model.fit(
        train_dataloader=train_dataloader,
        evaluator=evaluator,
        epochs=max(1, args.epochs),
        warmup_steps=warmup_steps,
        output_path=args.output_dir,
        show_progress_bar=True,
        evaluation_steps=0,
        save_best_model=True,
    )
    model.save(args.output_dir)

    summary = {
        "pairs_path": args.pairs_path,
        "output_dir": args.output_dir,
        "base_model_path": args.base_model_path,
        "device": args.device,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "dev_ratio": args.dev_ratio,
        "seed": args.seed,
        "warmup_ratio": args.warmup_ratio,
        "total_pairs": len(rows),
        "train_pairs": len(train_rows),
        "dev_pairs": len(dev_rows),
        "train_groups": len(train_group_ids),
        "dev_groups": len(dev_group_ids),
        "train_by_question_type": _count_by_question_type(train_rows),
        "dev_by_question_type": _count_by_question_type(dev_rows),
        "train_label_source": _count_by_source(train_rows),
        "dev_label_source": _count_by_source(dev_rows),
    }

    with open(
        os.path.join(args.output_dir, "training_summary.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a small in-domain CrossEncoder reranker from exported LoCoMo pairs."
    )
    parser.add_argument("--pairs-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--base-model-path",
        type=str,
        default="./models/cross-encoder-ms-marco-MiniLM-L6-v2",
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dev-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = train_reranker(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
