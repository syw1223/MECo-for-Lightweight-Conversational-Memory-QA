# LongMemEval Reproduction

This directory contains the LongMemEval evaluation pipeline for LightMem.

## Inputs

Prepare these paths outside version control:

- dataset: `./data/longmemeval_s_cleaned.json`
- embedding model: `./models/all-MiniLM-L6-v2`
- optional LLMLingua model: `./models/llmlingua-2-bert-base-multilingual-cased-meetingbank`
- local vector store output: `./qdrant/longmemeval`
- result output: `./results/longmemeval`

## Environment

```bash
export LIGHTMEM_API_KEY="your_api_key"
export LIGHTMEM_BASE_URL="https://api.openai.com/v1"
export LIGHTMEM_MODEL="gpt-4o-mini"
export LIGHTMEM_JUDGE_API_KEY="your_judge_api_key"
export LIGHTMEM_JUDGE_BASE_URL="https://api.openai.com/v1"
export LIGHTMEM_JUDGE_MODEL="gpt-4o-mini"
```

## Run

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

For local Qwen or another OpenAI-compatible server, set `LIGHTMEM_BASE_URL` to the server URL and use the corresponding model name.

## Summaries

After a run finishes:

```bash
python experiments/longmemeval/summarize_results.py --results-dir ./results/longmemeval
```
