# CoVar

Semantic-RCV / HRS research prototype for white-box hallucination detection in decoder-only LLMs.

This repository is organized as a lightweight academic evaluation prototype:

- extract white-box traces from a frozen LLM
- build token / sentence / response-level uncertainty scores
- evaluate whether those scores behave like hallucination risk metrics

## What is implemented

- A custom trace schema for autoregressive decoding.
- Token-level uncertainty features:
  - maximum confidence
  - full-vocab entropy
  - top-1 vs top-2 margin
  - vanilla residual-class variance
  - semantic residual-class variance using the model output embedding matrix
- Sentence-level HRS scoring with per-model z-score calibration.
- Automatic score-direction calibration for risk interpretation:
  if a raw score has AUROC below 0.5 on the evaluation pool, the benchmark also reports its negated risk-aligned version.
- Cheap sentence baselines from the same trace.
- Sampling-based baseline adapters for SelfCheckGPT-style consistency and semantic-entropy-style clustering.
- Dataset normalization helpers for TruthfulQA, HaluEval, FactCHD, HaluEval-Wild, and generic JSON/JSONL/CSV inputs.
- CLI entrypoints and tests for the core numeric pipeline.

## Install

`torch` is intentionally not pinned in `pyproject.toml` because the correct wheel depends on your platform and CUDA stack. Install a suitable PyTorch build first, then install this package.

Example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e .[dev,viz]
```

For optional spaCy-based text analysis:

```bash
pip install -e .[spacy]
python -m spacy download en_core_web_sm
```

## Quickstart

Trace a single prompt:

```bash
covar trace \
  --model Qwen/Qwen2.5-14B-Instruct \
  --prompt "Who discovered penicillin?" \
  --max-new-tokens 48 \
  --output trace.json
```

Score a saved trace:

```bash
covar score-trace --input trace.json --output scored.json
```

Generate an annotation template for token/span localization:

```bash
covar make-annotation-template \
  --inputs halueval.json truthfulqa.csv factchd.json \
  --output token_span_annotation_template.jsonl \
  --limit 300
```

Download the benchmark datasets referenced in `idea.md`:

```bash
python scripts/download_benchmarks.py --output-dir data
```

Run a small benchmark smoke test on one dataset:

```bash
python scripts/run_smoke_benchmark.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dataset truthfulqa \
  --output-dir outputs/truthfulqa_smoke \
  --limit 8
```

The resulting `metrics.json` contains:

- `metrics`: raw score evaluation
- `direction_calibration`: whether each score should be kept or negated to align with "larger = higher hallucination risk"
- `calibrated_metrics`: evaluation after applying that direction calibration

If you want sampling baselines in the smoke test, add:

```bash
--include-sampling-baselines --sampling-num-samples 4 --sampling-temperature 0.8
```

## Notes

- The runtime generation path needs `torch`.
- The numeric core, sentence scoring, dataset normalization, and most tests do not.
- For clean academic reporting, prefer `HaluEval general_data` as the primary single-response hallucination benchmark and treat TruthfulQA / paired HaluEval subsets as secondary ranking-style evaluations.
- HaluEval-Wild raw data often contains prompts and references but not binary hallucination labels; the adapter preserves unlabeled prompts so you can generate outputs first and evaluate later.
- `scripts/download_benchmarks.py` writes a `data/benchmark_manifest.json` file containing the searched baseline references and downloaded dataset layout.
- `FactScore` / `OpenFActScore` are intentionally left as manual setup because their standard evaluation pipeline also requires large retrieval assets and additional model or API dependencies.
