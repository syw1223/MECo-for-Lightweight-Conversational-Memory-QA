import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

from openai import OpenAI
from tqdm import tqdm
import torch

from lightmem.memory.lightmem import LightMemory


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_CANDIDATES = [
    ROOT_DIR / "data" / "longmemeval" / "longmemeval_s_cleaned.json",
    ROOT_DIR / "data" / "longmemeval" / "longmemeval_s.json",
    ROOT_DIR / "data" / "longmemeval_s.json",
]

DEFAULT_LLM_API_KEY = os.environ.get("LIGHTMEM_API_KEY", "")
DEFAULT_LLM_BASE_URL = os.environ.get("LIGHTMEM_BASE_URL", "https://poloai.top/v1")
DEFAULT_LLM_MODEL = os.environ.get("LIGHTMEM_LLM_MODEL", "gpt-4o-mini")
DEFAULT_JUDGE_API_KEY = os.environ.get("LIGHTMEM_JUDGE_API_KEY", DEFAULT_LLM_API_KEY)
DEFAULT_JUDGE_BASE_URL = os.environ.get("LIGHTMEM_JUDGE_BASE_URL", DEFAULT_LLM_BASE_URL)
DEFAULT_JUDGE_MODEL = os.environ.get("LIGHTMEM_JUDGE_MODEL", "gpt-4o-mini")
DEFAULT_LLMLINGUA_MODEL_PATH = os.environ.get(
    "LIGHTMEM_LLMLINGUA_MODEL_PATH", str(ROOT_DIR / "models" / "llmlingua2")
)
DEFAULT_EMBEDDING_MODEL_PATH = os.environ.get(
    "LIGHTMEM_EMBEDDING_MODEL_PATH", str(ROOT_DIR / "models" / "all-MiniLM-L6-v2")
)
DEFAULT_RESULTS_DIR = ROOT_DIR / "experiments" / "longmemeval" / "results_gpt"
DEFAULT_QDRANT_DIR = ROOT_DIR / "experiments" / "longmemeval" / "qdrant_data_gpt"
DEFAULT_COMPRESSION_RATE = 0.7
DEFAULT_DEVICE = os.environ.get("LIGHTMEM_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
DEFAULT_MEMORY_MANAGER_MAX_TOKENS = int(os.environ.get("LIGHTMEM_MEMORY_MANAGER_MAX_TOKENS", "16000"))
LOG_STREAM = None


class TeeStream:
    def __init__(self, *streams):
        self.streams = streams
        self.encoding = getattr(streams[0], "encoding", "utf-8") if streams else "utf-8"

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def start_log_capture(log_path: str | None) -> Path | None:
    global LOG_STREAM
    if not log_path:
        return None

    resolved_path = Path(log_path).expanduser().resolve()
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    LOG_STREAM = open(resolved_path, "a", encoding="utf-8", buffering=1)
    sys.stdout = TeeStream(sys.__stdout__, LOG_STREAM)
    sys.stderr = TeeStream(sys.__stderr__, LOG_STREAM)
    return resolved_path


def parse_args():
    parser = argparse.ArgumentParser(description="Run LightMem on LongMemEval with GPT-style APIs")
    parser.add_argument("--dataset", type=str, default=None, help="Path to longmemeval_s.json")
    parser.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--qdrant-dir", type=str, default=str(DEFAULT_QDRANT_DIR))
    parser.add_argument("--log-file", type=str, default=None, help="Optional file path to mirror stdout/stderr.")
    parser.add_argument("--llmlingua-model-path", type=str, default=DEFAULT_LLMLINGUA_MODEL_PATH)
    parser.add_argument("--embedding-model-path", type=str, default=DEFAULT_EMBEDDING_MODEL_PATH)
    parser.add_argument("--llm-api-key", type=str, default=DEFAULT_LLM_API_KEY)
    parser.add_argument("--llm-base-url", type=str, default=DEFAULT_LLM_BASE_URL)
    parser.add_argument("--llm-model", type=str, default=DEFAULT_LLM_MODEL)
    parser.add_argument("--judge-api-key", type=str, default=DEFAULT_JUDGE_API_KEY)
    parser.add_argument("--judge-base-url", type=str, default=DEFAULT_JUDGE_BASE_URL)
    parser.add_argument("--judge-model", type=str, default=DEFAULT_JUDGE_MODEL)
    parser.add_argument(
        "--compression-rate",
        type=float,
        default=DEFAULT_COMPRESSION_RATE,
        help="LLMLingua pre-compression rate. LightMem(0.7,512) uses 0.7.",
    )
    parser.add_argument(
        "--memory-manager-max-tokens",
        type=int,
        default=DEFAULT_MEMORY_MANAGER_MAX_TOKENS,
        help="Max completion tokens for LightMem memory-manager extraction calls.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=DEFAULT_DEVICE,
        help="Device for LLMLingua and embedding model, e.g. cuda, cuda:0, cpu.",
    )
    parser.add_argument(
        "--retrieval-limit",
        type=int,
        default=20,
        help="Number of memories retrieved for QA.",
    )
    parser.add_argument("--sample-limit", type=int, default=0, help="Only run the first N samples")
    parser.add_argument("--skip-existing", action="store_true", help="Skip questions with an existing result file")
    parser.add_argument(
        "--question-id",
        action="append",
        default=[],
        help="Run only the specified question_id. Repeat this flag for multiple ids.",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Split the dataset into N shards by index for parallel runs.",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="0-based shard index to run when --num-shards > 1.",
    )
    return parser.parse_args()


def resolve_dataset_path(explicit_path: str | None) -> Path:
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        return path

    for candidate in DEFAULT_DATA_CANDIDATES:
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(
        "Could not find longmemeval_s.json automatically. "
        "Pass --dataset /abs/path/to/longmemeval_s.json."
    )


def get_anscheck_prompt(task, question, answer, response, abstention=False):
    if not abstention:
        if task in ["single-session-user", "single-session-assistant", "multi-session"]:
            template = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, "
                "answer no. If the response is equivalent to the correct answer or contains "
                "all the intermediate steps to get the correct answer, you should also answer yes. "
                "If the response only contains a subset of the information required by the answer, "
                "answer no. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            prompt = template.format(question, answer, response)
        elif task == "temporal-reasoning":
            template = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, "
                "answer no. If the response is equivalent to the correct answer or contains "
                "all the intermediate steps to get the correct answer, you should also answer yes. "
                "If the response only contains a subset of the information required by the answer, "
                "answer no. In addition, do not penalize off-by-one errors for the number of days. "
                "If the question asks for the number of days/weeks/months, etc., and the model "
                "makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the "
                "model's response is still correct. \n\nQuestion: {}\n\nCorrect Answer: {}\n\n"
                "Model Response: {}\n\nIs the model response correct? Answer yes or no only."
            )
            prompt = template.format(question, answer, response)
        elif task == "knowledge-update":
            template = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response contains some previous information along with an updated answer, "
                "the response should be considered as correct as long as the updated answer is the "
                "required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            prompt = template.format(question, answer, response)
        elif task == "single-session-preference":
            template = (
                "I will give you a question, a rubric for desired personalized response, and a "
                "response from a model. Please answer yes if the response satisfies the desired "
                "response. Otherwise, answer no. The model does not need to reflect all the points "
                "in the rubric. The response is correct as long as it recalls and utilizes the user's "
                "personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            prompt = template.format(question, answer, response)
        else:
            raise NotImplementedError(f"Unsupported task type: {task}")
    else:
        template = (
            "I will give you an unanswerable question, an explanation, and a response from a model. "
            "Please answer yes if the model correctly identifies the question as unanswerable. "
            "The model could say that the information is incomplete, or some other information is "
            "given but the asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\n"
            "Model Response: {}\n\nDoes the model correctly identify the question as unanswerable? "
            "Answer yes or no only."
        )
        prompt = template.format(question, answer, response)
    return prompt


def true_or_false(response):
    if response is None:
        return False
    normalized = str(response).strip().lower()
    if not normalized:
        return False
    first_line = normalized.splitlines()[0].strip()
    tokens = first_line.replace(".", "").replace("!", "").replace(":", "").replace(";", "").split()
    if not tokens:
        return False
    head = tokens[0]
    if head in ("yes", "y"):
        return True
    if head in ("no", "n"):
        return False
    if "yes" in first_line:
        return True
    if "no" in first_line:
        return False
    return False


def empty_token_usage() -> dict:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }


def extract_token_usage(response) -> dict:
    token_usage = empty_token_usage()
    if hasattr(response, "usage") and response.usage:
        token_usage["prompt_tokens"] = int(getattr(response.usage, "prompt_tokens", 0) or 0)
        token_usage["completion_tokens"] = int(getattr(response.usage, "completion_tokens", 0) or 0)
        token_usage["total_tokens"] = int(getattr(response.usage, "total_tokens", 0) or 0)
    return token_usage


def accumulate_token_usage(total: dict, usage: dict, api_calls: int = 1) -> None:
    total["total_prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
    total["total_completion_tokens"] += int(usage.get("completion_tokens", 0) or 0)
    total["total_tokens"] += int(usage.get("total_tokens", 0) or 0)
    total["api_calls"] += int(api_calls)


class LLMModel:
    def __init__(self, model_name, api_key, base_url, max_tokens=2000, temperature=0.0, top_p=0.8):
        self.name = model_name
        self.api_key = api_key
        self.base_url = base_url
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def call_with_usage(self, messages: list, **kwargs):
        max_retries = kwargs.get("max_retries", 3)
        for attempt in range(max_retries):
            try:
                completion = self.client.chat.completions.create(
                    model=self.name,
                    messages=messages,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    stream=False,
                )
                return {
                    "content": completion.choices[0].message.content or "",
                    "token_usage": extract_token_usage(completion),
                }
            except Exception as e:
                print(f"[Retry {attempt + 1}/{max_retries}] {type(e).__name__}: {e}")
                if attempt == max_retries - 1:
                    raise

    def call(self, messages: list, **kwargs):
        return self.call_with_usage(messages, **kwargs)["content"]


def load_lightmem(collection_name: str, args):
    collection_path = Path(args.qdrant_dir).resolve() / collection_name
    config = {
        "pre_compress": True,
        "pre_compressor": {
            "model_name": "llmlingua-2",
            "configs": {
                "llmlingua_config": {
                    "model_name": str(Path(args.llmlingua_model_path).resolve()),
                    "device_map": args.device,
                    "use_llmlingua2": True,
                },
                "compress_config": {
                    "instruction": "",
                    "rate": args.compression_rate,
                    "target_token": -1,
                },
            },
        },
        "topic_segment": True,
        "precomp_topic_shared": True,
        "topic_segmenter": {
            "model_name": "llmlingua-2",
        },
        "messages_use": "user_only",
        "metadata_generate": True,
        "text_summary": True,
        "memory_manager": {
            "model_name": "openai",
            "configs": {
                "model": args.llm_model,
                "api_key": args.llm_api_key,
                "max_tokens": max(1, int(getattr(args, "memory_manager_max_tokens", 16000))),
                "openai_base_url": args.llm_base_url,
            },
        },
        "extract_threshold": 0.1,
        "index_strategy": "embedding",
        "text_embedder": {
            "model_name": "huggingface",
            "configs": {
                "model": str(Path(args.embedding_model_path).resolve()),
                "embedding_dims": 384,
                "model_kwargs": {"device": args.device},
            },
        },
        "retrieve_strategy": "embedding",
        "embedding_retriever": {
            "model_name": "qdrant",
            "configs": {
                "collection_name": collection_name,
                "embedding_model_dims": 384,
                "path": str(collection_path),
                "on_disk": True,
            },
        },
        "update": "offline",
    }
    return LightMemory.from_config(config)


def ensure_paths(args):
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    Path(args.qdrant_dir).mkdir(parents=True, exist_ok=True)
    for path_str, label in [
        (args.llmlingua_model_path, "LLMLingua-2 model"),
        (args.embedding_model_path, "embedding model"),
    ]:
        path = Path(path_str).resolve()
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")
    if not args.llm_api_key or not args.judge_api_key:
        raise ValueError("LLM/Judge API keys must not be empty.")
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1.")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard-index must satisfy 0 <= shard_index < num_shards.")
    if args.retrieval_limit < 1:
        raise ValueError("--retrieval-limit must be >= 1.")


def select_samples(data: list[dict], args) -> list[dict]:
    selected = data
    if args.question_id:
        selected_ids = set(args.question_id)
        selected = [item for item in selected if item["question_id"] in selected_ids]

    if args.num_shards > 1:
        selected = [
            item for idx, item in enumerate(selected) if idx % args.num_shards == args.shard_index
        ]

    if args.sample_limit > 0:
        selected = selected[: args.sample_limit]

    return selected


def main():
    args = parse_args()
    log_path = start_log_capture(args.log_file)
    dataset_path = resolve_dataset_path(args.dataset)
    ensure_paths(args)

    llm_judge = LLMModel(args.judge_model, args.judge_api_key, args.judge_base_url)
    llm = LLMModel(args.llm_model, args.llm_api_key, args.llm_base_url)

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data = select_samples(data, args)

    init_result = {
        "add_input_prompt": [],
        "add_output_prompt": [],
        "api_call_nums": 0,
    }

    log(f"Dataset: {dataset_path}")
    log(f"Samples: {len(data)}")
    log(f"Results dir: {Path(args.results_dir).resolve()}")
    log(f"Qdrant dir: {Path(args.qdrant_dir).resolve()}")
    if log_path is not None:
        log(f"Log file: {log_path}")
    log(f"Device: {args.device}")
    log(f"Retrieval limit: {args.retrieval_limit}")
    if args.question_id:
        log(f"Question ids: {', '.join(args.question_id)}")
    if args.num_shards > 1:
        log(f"Shard: {args.shard_index + 1}/{args.num_shards}")

    if not data:
        log("No samples selected. Nothing to run.")
        return

    for item_idx, item in enumerate(tqdm(data), start=1):
        question_id = item["question_id"]
        output_path = Path(args.results_dir) / f"result_{question_id}.json"
        if args.skip_existing and output_path.exists():
            log(f"[{item_idx}/{len(data)}] Skip existing question_id={question_id}")
            continue

        lightmem = load_lightmem(collection_name=question_id, args=args)
        sessions = copy.deepcopy(item["haystack_sessions"])
        timestamps = item["haystack_dates"]
        total_messages = sum(len(session) for session in sessions)
        total_turn_pairs = sum(len(session) // 2 for session in sessions)
        log(
            f"[{item_idx}/{len(data)}] Start question_id={question_id} "
            f"type={item['question_type']} sessions={len(sessions)} "
            f"messages={total_messages} turn_pairs={total_turn_pairs}"
        )

        results_list = []
        time_start = time.time()
        processed_turns = 0

        for session_idx, (session, timestamp) in enumerate(zip(sessions, timestamps), start=1):
            while session and session[0]["role"] != "user":
                session.pop(0)
            num_turns = len(session) // 2
            if session_idx == 1 or session_idx % 10 == 0 or session_idx == len(sessions):
                log(
                    f"[{question_id}] Session {session_idx}/{len(sessions)} "
                    f"turn_pairs={num_turns} processed_turns={processed_turns}"
                )
            for turn_idx in range(num_turns):
                turn_messages = session[turn_idx * 2 : turn_idx * 2 + 2]
                if (
                    len(turn_messages) < 2
                    or turn_messages[0]["role"] != "user"
                    or turn_messages[1]["role"] != "assistant"
                ):
                    continue
                for msg in turn_messages:
                    msg["time_stamp"] = timestamp
                is_last_turn = session is sessions[-1] and turn_idx == num_turns - 1
                result = lightmem.add_memory(
                    messages=turn_messages,
                    force_segment=is_last_turn,
                    force_extract=is_last_turn,
                )
                processed_turns += 1
                if result != init_result:
                    results_list.append(result)
                    log(
                        f"[{question_id}] add_memory triggered at "
                        f"session={session_idx}/{len(sessions)} "
                        f"turn={turn_idx + 1}/{num_turns} processed_turns={processed_turns} "
                        f"api_calls={result.get('api_call_nums', 0)} "
                        f"trigger_count={len(results_list)}"
                    )
                elif processed_turns % 50 == 0:
                    log(
                        f"[{question_id}] Progress processed_turns={processed_turns}/"
                        f"{total_turn_pairs}"
                    )

        construction_time = time.time() - time_start
        total_api_calls = sum(result.get("api_call_nums", 0) for result in results_list)
        construction_memory_token_stats = lightmem.get_token_statistics()
        log(
            f"[{question_id}] Construction finished in {construction_time:.2f}s "
            f"trigger_count={len(results_list)} total_api_calls={total_api_calls}"
        )
        log(
            f"[{question_id}] Memory tokens after construction: "
            f"add={construction_memory_token_stats['llm']['add_memory']['total_tokens']} "
            f"update={construction_memory_token_stats['llm']['update']['total_tokens']} "
            f"summarize={construction_memory_token_stats['llm']['summarize']['total_tokens']}"
        )

        retrieve_start = time.time()
        related_memories = lightmem.retrieve(item["question"], limit=args.retrieval_limit)
        retrieve_time = time.time() - retrieve_start
        post_retrieval_memory_token_stats = lightmem.get_token_statistics()
        log(
            f"[{question_id}] Retrieve finished in {retrieve_time:.2f}s "
            f"retrieved={len(related_memories) if related_memories is not None else 0}"
        )
        sample_token_stats = {
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_tokens": 0,
            "api_calls": 0,
        }
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": (
                    f"Question time:{item['question_date']} and question:{item['question']}\n"
                    f"Please answer the question based on the following memories: {str(related_memories)}"
                ),
            },
        ]
        qa_start = time.time()
        qa_result = llm.call_with_usage(messages)
        qa_time = time.time() - qa_start
        generated_answer = qa_result["content"]
        qa_token_usage = qa_result["token_usage"]
        accumulate_token_usage(sample_token_stats, qa_token_usage)
        log(f"[{question_id}] QA finished in {qa_time:.2f}s")
        log(
            f"[{question_id}] QA tokens: prompt={qa_token_usage['prompt_tokens']} "
            f"completion={qa_token_usage['completion_tokens']} total={qa_token_usage['total_tokens']}"
        )

        if "abs" in question_id:
            prompt = get_anscheck_prompt(
                item["question_type"], item["question"], item["answer"], generated_answer, abstention=True
            )
        else:
            prompt = get_anscheck_prompt(
                item["question_type"], item["question"], item["answer"], generated_answer
            )

        judge_start = time.time()
        judge_result = llm_judge.call_with_usage([{"role": "user", "content": prompt}])
        judge_time = time.time() - judge_start
        response = judge_result["content"]
        judge_token_usage = judge_result["token_usage"]
        accumulate_token_usage(sample_token_stats, judge_token_usage)
        correct = 1 if true_or_false(response) else 0
        log(f"[{question_id}] Judge finished in {judge_time:.2f}s correct={correct}")
        log(
            f"[{question_id}] Judge tokens: prompt={judge_token_usage['prompt_tokens']} "
            f"completion={judge_token_usage['completion_tokens']} total={judge_token_usage['total_tokens']}"
        )

        save_data = {
            "question_id": question_id,
            "question_type": item["question_type"],
            "results": results_list,
            "construction_time": construction_time,
            "retrieval_time": retrieve_time,
            "qa_time": qa_time,
            "judge_time": judge_time,
            "generated_answer": generated_answer,
            "ground_truth": item["answer"],
            "judge_response": response,
            "correct": correct,
            "memory_token_stats": {
                "construction": construction_memory_token_stats,
                "post_retrieval": post_retrieval_memory_token_stats,
            },
            "token_usage": {
                "qa": qa_token_usage,
                "judge": judge_token_usage,
            },
            "token_stats": sample_token_stats,
            "run_config": {
                "dataset": str(dataset_path),
                "results_dir": str(Path(args.results_dir).resolve()),
                "qdrant_dir": str(Path(args.qdrant_dir).resolve()),
                "llm_model": args.llm_model,
                "judge_model": args.judge_model,
                "device": args.device,
                "compression_rate": args.compression_rate,
                "retrieval_limit": args.retrieval_limit,
                "num_shards": args.num_shards,
                "shard_index": args.shard_index,
            },
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)
        log(f"[{item_idx}/{len(data)}] Saved {output_path}")


if __name__ == "__main__":
    main()
