# LightMem

This repository contains the anonymous code release for **LightMem**, a lightweight memory-augmented generation framework for long-term memory question answering.

The code supports the main components used in the paper:

- memory construction and update;
- retrieval over long-term memory;
- evidence fusion and budgeted context compilation;
- QA generation and LLM-based evaluation on LoCoMo and LongMemEval.

No model checkpoints, raw benchmark files, generated vector stores, logs, or result files are committed. Please download the public datasets and pretrained models separately.

## Installation

```bash
conda create -n lightmem python=3.11 -y
conda activate lightmem
pip install -e .
```

Optional local-model dependencies:

```bash
pip install -e ".[llms]"
```

## Environment

Copy `.env.example` to `.env` or export the same variables in your shell:

```bash
export LIGHTMEM_API_KEY="your_api_key"
export LIGHTMEM_BASE_URL="https://api.openai.com/v1"
export LIGHTMEM_MODEL="gpt-4o-mini"
export LIGHTMEM_JUDGE_API_KEY="your_judge_api_key"
export LIGHTMEM_JUDGE_BASE_URL="https://api.openai.com/v1"
export LIGHTMEM_JUDGE_MODEL="gpt-4o-mini"
```

For local or OpenAI-compatible inference servers, set `LIGHTMEM_BASE_URL` to the server endpoint and set the API key to the value required by that server.

## Required External Assets

Place datasets and models outside git-tracked paths, for example under `./data/` and `./models/`:

- LoCoMo dataset JSON;
- LongMemEval cleaned JSON;
- `sentence-transformers/all-MiniLM-L6-v2` or another embedding model;
- `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank`;
- optional local LLM checkpoints for Qwen or other OpenAI-compatible backends.

The repository `.gitignore` excludes these directories by default.

## LoCoMo

See [`experiments/locomo/readme.md`](experiments/locomo/readme.md).

Typical QA/evaluation command:

```bash
python experiments/locomo/search_locomo.py \
  --dataset ./data/locomo.json \
  --qdrant-dir ./qdrant/locomo \
  --output-dir ./results/locomo \
  --retrieval-mode combined \
  --total-limit 60 \
  --embedder huggingface \
  --embedding-model-path ./models/all-MiniLM-L6-v2 \
  --llm-api-key "$LIGHTMEM_API_KEY" \
  --llm-base-url "$LIGHTMEM_BASE_URL" \
  --llm-model "$LIGHTMEM_MODEL" \
  --judge-api-key "$LIGHTMEM_JUDGE_API_KEY" \
  --judge-base-url "$LIGHTMEM_JUDGE_BASE_URL" \
  --judge-model "$LIGHTMEM_JUDGE_MODEL"
```

## LongMemEval

See [`experiments/longmemeval/readme.md`](experiments/longmemeval/readme.md).

Typical command:

```bash
python experiments/longmemeval/run_lightmem_gpt.py \
  --dataset ./data/longmemeval_s_cleaned.json \
  --results-dir ./results/longmemeval \
  --qdrant-dir ./qdrant/longmemeval \
  --llm-api-key "$LIGHTMEM_API_KEY" \
  --llm-base-url "$LIGHTMEM_BASE_URL" \
  --llm-model "$LIGHTMEM_MODEL" \
  --judge-api-key "$LIGHTMEM_JUDGE_API_KEY" \
  --judge-base-url "$LIGHTMEM_JUDGE_BASE_URL" \
  --judge-model "$LIGHTMEM_JUDGE_MODEL"
```

Run `python experiments/longmemeval/run_lightmem_gpt.py --help` for the full configuration surface.

## Repository Layout

```text
src/lightmem/                 Core LightMem package
experiments/locomo/           LoCoMo reproduction scripts
experiments/longmemeval/      LongMemEval reproduction scripts
dataset/                      Dataset loader utilities
examples/                     Minimal usage examples
mcp/                          Optional MCP server integration
```

## Notes for Anonymous Review

- Do not commit `.env`, API keys, logs, result JSON files, vector stores, or model checkpoints.
- Keep generated artifacts under ignored directories such as `results/`, `logs/`, `qdrant/`, `models/`, and `data/`.
- The paper should cite the anonymous repository URL, e.g. `The code is available at: https://anonymous.4open.science/r/<REPO-ID>/`.
