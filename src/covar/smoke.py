from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from covar.baselines import SelfCheckGPTBaseline, SemanticEntropyBaseline, cheap_sentence_baselines
from covar.calibration import SentenceRiskScorer
from covar.datasets import load_examples
from covar.evaluation import aggregate_record_score, evaluate_binary_scores
from covar.resources import default_eval_path
from covar.runner import HFGenerationRunner, SamplingConfig


def run_smoke_benchmark(
    *,
    model_name: str,
    dataset_name: str,
    input_path: str | Path | None,
    output_dir: str | Path,
    limit: int | None = 16,
    max_new_tokens: int = 64,
    top_k_trace: int = 10,
    reducer: str = "max",
    include_sampling_baselines: bool = False,
    sampling_temperature: float = 0.8,
    sampling_num_samples: int = 4,
    seed: int | None = None,
    alpha: float | None = None,
    beta: float | None = None,
) -> dict[str, Any]:
    resolved_input = Path(input_path) if input_path is not None else default_eval_path(dataset_name)
    if resolved_input is None:
        raise ValueError(f"No default input path registered for dataset `{dataset_name}`.")

    examples = load_examples(resolved_input, dataset_name=dataset_name)
    if limit is not None:
        examples = examples[:limit]

    runner = HFGenerationRunner.from_pretrained(model_name)
    trace_config = SamplingConfig(
        max_new_tokens=max_new_tokens,
        top_k_trace=top_k_trace,
        seed=seed,
    )
    sampling_config = SamplingConfig(
        max_new_tokens=max_new_tokens,
        top_k_trace=top_k_trace,
        seed=seed,
        do_sample=True,
        temperature=sampling_temperature,
        top_p=1.0,
    )

    traces = []
    response_texts: list[str] = []
    for example in examples:
        if example.response:
            trace = runner.trace_response(example.prompt or "", example.response, top_k=top_k_trace)
            response_text = example.response
        else:
            trace = runner.generate(example.prompt or "", trace_config)
            response_text = trace.generated_text
        traces.append(trace)
        response_texts.append(response_text)

    scorer = SentenceRiskScorer(alpha_override=alpha, beta_override=beta)
    scorer.fit(traces)

    sample_fn = None
    if include_sampling_baselines:
        def _sample_fn(prompt: str, num_samples: int, temperature: float) -> list[str]:
            config = SamplingConfig(
                max_new_tokens=max_new_tokens,
                top_k_trace=top_k_trace,
                seed=seed,
                do_sample=True,
                temperature=temperature,
                top_p=1.0,
            )
            return runner.sample_texts(prompt, num_samples=num_samples, config=config)

        sample_fn = _sample_fn

    selfcheck = None
    semantic_entropy = None
    if sample_fn is not None:
        selfcheck = SelfCheckGPTBaseline(sample_fn=sample_fn, num_samples=sampling_num_samples, temperature=sampling_temperature)
        semantic_entropy = SemanticEntropyBaseline(sample_fn=sample_fn, num_samples=sampling_num_samples, temperature=sampling_temperature)

    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for example, trace, response_text in zip(examples, traces, response_texts, strict=True):
        sentence_spans, token_risks, sentence_risks = scorer.score_trace(trace)
        aggregated_scores = {
            "hrs": aggregate_record_score(sentence_risks, reducer=reducer),
        }
        aggregated_scores.update(_aggregate_cheap_baselines(sentence_risks, reducer=reducer))

        baseline_details: dict[str, Any] = {}
        if selfcheck is not None and semantic_entropy is not None and example.prompt:
            selfcheck_scores = selfcheck.score_response(example.prompt, response_text)
            semantic_entropy_scores = semantic_entropy.score_prompt(example.prompt, candidate_response=response_text)
            aggregated_scores["selfcheckgpt"] = float(selfcheck_scores["response_score"])
            aggregated_scores["semantic_entropy"] = float(semantic_entropy_scores["semantic_entropy"])
            baseline_details["selfcheckgpt"] = selfcheck_scores
            baseline_details["semantic_entropy"] = semantic_entropy_scores

        records.append(
            {
                **example.to_dict(),
                "response": response_text,
                "trace": trace.to_dict(),
                "sentence_spans": [sentence_span.to_dict() for sentence_span in sentence_spans],
                "token_risks": [token_risk.to_dict() for token_risk in token_risks],
                "sentence_risks": [sentence_risk.to_dict() for sentence_risk in sentence_risks],
                "aggregated_scores": aggregated_scores,
                "baseline_details": baseline_details,
            }
        )

    metrics = _evaluate_aggregated_scores(records)
    direction_calibration = _direction_calibration(records)
    calibrated_metrics = _evaluate_aggregated_scores(records, score_key="calibrated_scores")
    summary = {
        "model_name": model_name,
        "dataset_name": dataset_name,
        "input_path": str(resolved_input),
        "num_examples": len(records),
        "max_new_tokens": max_new_tokens,
        "top_k_trace": top_k_trace,
        "reducer": reducer,
        "include_sampling_baselines": include_sampling_baselines,
        "sampling_num_samples": sampling_num_samples,
        "sampling_temperature": sampling_temperature,
        "seed": seed,
        "alpha": alpha,
        "beta": beta,
        "metrics": metrics,
        "direction_calibration": direction_calibration,
        "calibrated_metrics": calibrated_metrics,
    }

    (output_root / "records.jsonl").write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + ("\n" if records else ""),
        encoding="utf-8",
    )
    (output_root / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _aggregate_cheap_baselines(sentence_risks: list[Any], *, reducer: str) -> dict[str, float]:
    aggregated: dict[str, float] = {}
    for name, scores in cheap_sentence_baselines(sentence_risks).items():
        aggregated[name] = _aggregate_scalar_scores(scores, reducer=reducer)
    return aggregated


def _aggregate_scalar_scores(values: list[float], *, reducer: str) -> float:
    if not values:
        return 0.0
    if reducer == "mean":
        return float(sum(values) / len(values))
    if reducer == "sum":
        return float(sum(values))
    return float(max(values))


def _evaluate_aggregated_scores(records: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    return _evaluate_record_score_group(records, score_key="aggregated_scores")


def _evaluate_record_score_group(
    records: list[dict[str, Any]],
    *,
    score_key: str,
) -> dict[str, dict[str, float]]:
    score_names = sorted({score_name for record in records for score_name in record.get(score_key, {})})
    metrics: dict[str, dict[str, float]] = {}
    for score_name in score_names:
        labels: list[int] = []
        scores: list[float] = []
        for record in records:
            label = record.get("label")
            score = record.get(score_key, {}).get(score_name)
            if label is None or score is None:
                continue
            labels.append(int(label))
            scores.append(float(score))
        if labels:
            metrics[score_name] = evaluate_binary_scores(labels, scores)
    return metrics


def _direction_calibration(records: list[dict[str, Any]]) -> dict[str, dict[str, float | str]]:
    from sklearn.metrics import roc_auc_score

    score_names = sorted({score_name for record in records for score_name in record.get("aggregated_scores", {})})
    calibration: dict[str, dict[str, float | str]] = {}
    for score_name in score_names:
        labels: list[int] = []
        scores: list[float] = []
        for record in records:
            label = record.get("label")
            score = record.get("aggregated_scores", {}).get(score_name)
            if label is None or score is None:
                continue
            labels.append(int(label))
            scores.append(float(score))
        if not labels:
            continue
        raw_auroc = float(roc_auc_score(labels, scores)) if len(set(labels)) >= 2 else float("nan")
        sign = -1.0 if raw_auroc < 0.5 else 1.0
        calibrated_scores = [sign * score for score in scores]
        calibrated_auroc = float(roc_auc_score(labels, calibrated_scores)) if len(set(labels)) >= 2 else float("nan")
        calibration[score_name] = {
            "sign": "negate" if sign < 0 else "keep",
            "raw_auroc": raw_auroc,
            "calibrated_auroc": calibrated_auroc,
        }
        for record in records:
            raw_score = record.get("aggregated_scores", {}).get(score_name)
            if raw_score is None:
                continue
            record.setdefault("calibrated_scores", {})[score_name] = sign * float(raw_score)
    return calibration
