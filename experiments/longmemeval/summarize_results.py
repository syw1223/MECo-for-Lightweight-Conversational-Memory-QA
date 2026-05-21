import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_CANDIDATES = [
    ROOT_DIR / "data" / "longmemeval" / "longmemeval_s_cleaned.json",
    ROOT_DIR / "data" / "longmemeval" / "longmemeval_s.json",
    ROOT_DIR / "data" / "longmemeval_s.json",
]
DEFAULT_RESULTS_DIR = ROOT_DIR / "experiments" / "longmemeval" / "results_gpt"


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize LightMem LongMemEval results.")
    parser.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--dataset", type=str, default=None, help="Optional dataset path for coverage stats.")
    parser.add_argument(
        "--show-missing",
        type=int,
        default=10,
        help="How many missing question_ids to print when dataset is available.",
    )
    return parser.parse_args()


def resolve_dataset_path(explicit_path: str | None) -> Path | None:
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        return path

    for candidate in DEFAULT_DATA_CANDIDATES:
        if candidate.exists():
            return candidate.resolve()
    return None


def safe_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def as_float(value, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def get_nested(data: dict, *keys, default=None):
    current = data
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key)
        if current is None:
            return default
    return current


def print_token_block(name: str, stats: dict, total_samples: int) -> None:
    print(f"  {name}:")
    print(
        "    "
        f"prompt_total={stats['prompt_total']:.0f} "
        f"completion_total={stats['completion_total']:.0f} "
        f"tokens_total={stats['tokens_total']:.0f} "
        f"calls_total={stats['calls_total']:.0f}"
    )
    print(
        "    "
        f"prompt_avg={stats['prompt_total'] / total_samples:.2f} "
        f"completion_avg={stats['completion_total'] / total_samples:.2f} "
        f"tokens_avg={stats['tokens_total'] / total_samples:.2f} "
        f"calls_avg={stats['calls_total'] / total_samples:.2f}"
    )


def main():
    args = parse_args()
    results_dir = Path(args.results_dir).expanduser().resolve()
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    result_files = sorted(results_dir.glob("result_*.json"))
    if not result_files:
        print(f"No result files found in {results_dir}")
        return

    results = []
    for path in result_files:
        with open(path, "r", encoding="utf-8") as f:
            results.append(json.load(f))

    total = len(results)
    total_correct = sum(int(item.get("correct", 0)) for item in results)
    accuracies_by_type = defaultdict(list)
    construction_times = []
    retrieval_times = []
    qa_times = []
    judge_times = []
    end_to_end_llm_tokens = []
    module_token_stats = {
        "memory_add": {"prompt_total": 0.0, "completion_total": 0.0, "tokens_total": 0.0, "calls_total": 0.0},
        "memory_update": {"prompt_total": 0.0, "completion_total": 0.0, "tokens_total": 0.0, "calls_total": 0.0},
        "memory_summarize": {"prompt_total": 0.0, "completion_total": 0.0, "tokens_total": 0.0, "calls_total": 0.0},
        "memory_llm_total": {"prompt_total": 0.0, "completion_total": 0.0, "tokens_total": 0.0, "calls_total": 0.0},
        "qa": {"prompt_total": 0.0, "completion_total": 0.0, "tokens_total": 0.0, "calls_total": 0.0},
        "judge": {"prompt_total": 0.0, "completion_total": 0.0, "tokens_total": 0.0, "calls_total": 0.0},
        "qa_judge_total": {"prompt_total": 0.0, "completion_total": 0.0, "tokens_total": 0.0, "calls_total": 0.0},
        "end_to_end_llm": {"prompt_total": 0.0, "completion_total": 0.0, "tokens_total": 0.0, "calls_total": 0.0},
    }
    retrieval_embedding_call_deltas = []

    for item in results:
        qtype = item.get("question_type", "unknown")
        accuracies_by_type[qtype].append(int(item.get("correct", 0)))
        construction_times.append(float(item.get("construction_time", 0.0) or 0.0))
        retrieval_times.append(float(item.get("retrieval_time", 0.0) or 0.0))
        qa_times.append(float(item.get("qa_time", 0.0) or 0.0))
        judge_times.append(float(item.get("judge_time", 0.0) or 0.0))

        memory_add_prompt = as_float(get_nested(item, "memory_token_stats", "construction", "llm", "add_memory", "prompt_tokens"))
        memory_add_completion = as_float(get_nested(item, "memory_token_stats", "construction", "llm", "add_memory", "completion_tokens"))
        memory_add_total = as_float(get_nested(item, "memory_token_stats", "construction", "llm", "add_memory", "total_tokens"))
        memory_add_calls = as_float(get_nested(item, "memory_token_stats", "construction", "llm", "add_memory", "calls"))

        memory_update_prompt = as_float(get_nested(item, "memory_token_stats", "construction", "llm", "update", "prompt_tokens"))
        memory_update_completion = as_float(get_nested(item, "memory_token_stats", "construction", "llm", "update", "completion_tokens"))
        memory_update_total = as_float(get_nested(item, "memory_token_stats", "construction", "llm", "update", "total_tokens"))
        memory_update_calls = as_float(get_nested(item, "memory_token_stats", "construction", "llm", "update", "calls"))

        memory_summarize_prompt = as_float(get_nested(item, "memory_token_stats", "construction", "llm", "summarize", "prompt_tokens"))
        memory_summarize_completion = as_float(get_nested(item, "memory_token_stats", "construction", "llm", "summarize", "completion_tokens"))
        memory_summarize_total = as_float(get_nested(item, "memory_token_stats", "construction", "llm", "summarize", "total_tokens"))
        memory_summarize_calls = as_float(get_nested(item, "memory_token_stats", "construction", "llm", "summarize", "calls"))

        memory_llm_prompt = memory_add_prompt + memory_update_prompt + memory_summarize_prompt
        memory_llm_completion = memory_add_completion + memory_update_completion + memory_summarize_completion
        memory_llm_total = as_float(get_nested(item, "memory_token_stats", "construction", "summary", "total_llm_tokens"))
        if memory_llm_total == 0.0:
            memory_llm_total = memory_add_total + memory_update_total + memory_summarize_total
        memory_llm_calls = as_float(get_nested(item, "memory_token_stats", "construction", "summary", "total_llm_calls"))
        if memory_llm_calls == 0.0:
            memory_llm_calls = memory_add_calls + memory_update_calls + memory_summarize_calls

        qa_prompt = as_float(get_nested(item, "token_usage", "qa", "prompt_tokens"))
        qa_completion = as_float(get_nested(item, "token_usage", "qa", "completion_tokens"))
        qa_total = as_float(get_nested(item, "token_usage", "qa", "total_tokens"))
        qa_calls = 1.0 if get_nested(item, "token_usage", "qa") is not None else 0.0

        judge_prompt = as_float(get_nested(item, "token_usage", "judge", "prompt_tokens"))
        judge_completion = as_float(get_nested(item, "token_usage", "judge", "completion_tokens"))
        judge_total = as_float(get_nested(item, "token_usage", "judge", "total_tokens"))
        judge_calls = 1.0 if get_nested(item, "token_usage", "judge") is not None else 0.0

        qa_judge_prompt = qa_prompt + judge_prompt
        qa_judge_completion = qa_completion + judge_completion
        qa_judge_total = as_float(get_nested(item, "token_stats", "total_tokens"))
        if qa_judge_total == 0.0:
            qa_judge_total = qa_total + judge_total
        qa_judge_calls = as_float(get_nested(item, "token_stats", "api_calls"))
        if qa_judge_calls == 0.0:
            qa_judge_calls = qa_calls + judge_calls

        end_to_end_prompt = memory_llm_prompt + qa_judge_prompt
        end_to_end_completion = memory_llm_completion + qa_judge_completion
        end_to_end_total = memory_llm_total + qa_judge_total
        end_to_end_calls = memory_llm_calls + qa_judge_calls
        end_to_end_llm_tokens.append(end_to_end_total)

        construction_embedding_calls = as_float(
            get_nested(item, "memory_token_stats", "construction", "embedding", "total_calls")
        )
        post_retrieval_embedding_calls = as_float(
            get_nested(item, "memory_token_stats", "post_retrieval", "embedding", "total_calls")
        )
        retrieval_embedding_call_deltas.append(post_retrieval_embedding_calls - construction_embedding_calls)

        stats_map = {
            "memory_add": (memory_add_prompt, memory_add_completion, memory_add_total, memory_add_calls),
            "memory_update": (memory_update_prompt, memory_update_completion, memory_update_total, memory_update_calls),
            "memory_summarize": (
                memory_summarize_prompt,
                memory_summarize_completion,
                memory_summarize_total,
                memory_summarize_calls,
            ),
            "memory_llm_total": (memory_llm_prompt, memory_llm_completion, memory_llm_total, memory_llm_calls),
            "qa": (qa_prompt, qa_completion, qa_total, qa_calls),
            "judge": (judge_prompt, judge_completion, judge_total, judge_calls),
            "qa_judge_total": (qa_judge_prompt, qa_judge_completion, qa_judge_total, qa_judge_calls),
            "end_to_end_llm": (end_to_end_prompt, end_to_end_completion, end_to_end_total, end_to_end_calls),
        }
        for name, (prompt_total, completion_total, tokens_total, calls_total) in stats_map.items():
            module_token_stats[name]["prompt_total"] += prompt_total
            module_token_stats[name]["completion_total"] += completion_total
            module_token_stats[name]["tokens_total"] += tokens_total
            module_token_stats[name]["calls_total"] += calls_total

    print(f"Results dir: {results_dir}")
    print(f"Completed samples: {total}")
    print(f"Accuracy: {total_correct}/{total} = {total_correct / total:.4f}")
    print(f"Avg construction_time: {safe_mean(construction_times):.2f}s")
    print(f"Avg retrieval_time: {safe_mean(retrieval_times):.2f}s")
    print(f"Avg qa_time: {safe_mean(qa_times):.2f}s")
    print(f"Avg judge_time: {safe_mean(judge_times):.2f}s")
    print(f"Avg end_to_end_llm_tokens(sample): {safe_mean(end_to_end_llm_tokens):.2f}")
    print(f"Avg retrieval_embedding_calls(sample): {safe_mean(retrieval_embedding_call_deltas):.2f}")

    print("\nToken statistics:")
    print_token_block("memory_add", module_token_stats["memory_add"], total)
    print_token_block("memory_update", module_token_stats["memory_update"], total)
    print_token_block("memory_summarize", module_token_stats["memory_summarize"], total)
    print_token_block("memory_llm_total", module_token_stats["memory_llm_total"], total)
    print_token_block("qa", module_token_stats["qa"], total)
    print_token_block("judge", module_token_stats["judge"], total)
    print_token_block("qa_judge_total", module_token_stats["qa_judge_total"], total)
    print_token_block("end_to_end_llm", module_token_stats["end_to_end_llm"], total)

    print("\nAccuracy by question_type:")
    for qtype in sorted(accuracies_by_type):
        values = accuracies_by_type[qtype]
        correct = sum(values)
        print(f"  {qtype}: {correct}/{len(values)} = {correct / len(values):.4f}")

    dataset_path = resolve_dataset_path(args.dataset)
    if dataset_path is None:
        return

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    expected_ids = [item["question_id"] for item in dataset]
    expected_by_type = Counter(item["question_type"] for item in dataset)
    observed_ids = {item["question_id"] for item in results}
    missing_ids = [qid for qid in expected_ids if qid not in observed_ids]

    print(f"\nDataset: {dataset_path}")
    print(f"Dataset samples: {len(dataset)}")
    print(f"Coverage: {total}/{len(dataset)} = {total / len(dataset):.4f}")

    print("\nCoverage by question_type:")
    observed_by_type = Counter(item.get("question_type", "unknown") for item in results)
    for qtype in sorted(expected_by_type):
        covered = observed_by_type.get(qtype, 0)
        expected = expected_by_type[qtype]
        print(f"  {qtype}: {covered}/{expected} = {covered / expected:.4f}")

    if missing_ids:
        print(f"\nMissing question_ids: {len(missing_ids)}")
        for qid in missing_ids[: args.show_missing]:
            print(f"  {qid}")
        if len(missing_ids) > args.show_missing:
            print(f"  ... ({len(missing_ids) - args.show_missing} more)")


if __name__ == "__main__":
    main()
