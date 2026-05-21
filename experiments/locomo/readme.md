# LoCoMo Reproduction

This directory contains the LoCoMo retrieval and QA evaluation scripts for LightMem.

## Inputs

Prepare these paths outside version control:

- dataset: `./data/locomo.json`
- embedding model: `./models/all-MiniLM-L6-v2`
- vector store: `./qdrant/locomo`
- result output: `./results/locomo`

## Run QA/Evaluation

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

Useful options:

- `--enable-summary`: retrieve summary memories in addition to text memories.
- `--compiler-target-token-budget`: set an evidence token budget before answer generation.
- `--compiler-enable-adaptive-truncation`: enable adaptive truncation in the compiler.
- `--enable-comp-chooser`: enable the optional candidate chooser used by the compiler pipeline.

Generated files under `logs/`, `results/`, and `qdrant*/` are intentionally gitignored.
