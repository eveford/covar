from __future__ import annotations

from typing import Any

from covar.text_features import split_sentences
from covar.types import SentenceRisk, TokenRisk
from covar.utils import span_overlap


def best_f1_threshold(labels: list[int], scores: list[float]) -> tuple[float, float]:
    from sklearn.metrics import f1_score

    thresholds = sorted(set(scores))
    if not thresholds:
        return 0.0, 0.0
    best_threshold = thresholds[0]
    best_score = -1.0
    for threshold in thresholds:
        preds = [1 if score >= threshold else 0 for score in scores]
        score = f1_score(labels, preds, zero_division=0)
        if score > best_score:
            best_score = float(score)
            best_threshold = float(threshold)
    return best_threshold, best_score


def evaluate_binary_scores(labels: list[int], scores: list[float]) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

    if len(labels) != len(scores):
        raise ValueError("labels and scores must have the same length.")

    threshold, best_f1 = best_f1_threshold(labels, scores)
    preds = [1 if score >= threshold else 0 for score in scores]
    precision, recall, _, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)

    metrics = {
        "threshold": float(threshold),
        "best_f1": float(best_f1),
        "precision": float(precision),
        "recall": float(recall),
        "auprc": float(average_precision_score(labels, scores)),
    }
    if len(set(labels)) >= 2:
        metrics["auroc"] = float(roc_auc_score(labels, scores))
    else:
        metrics["auroc"] = float("nan")
    return metrics


def aggregate_record_score(sentence_risks: list[SentenceRisk], *, reducer: str = "max") -> float:
    if not sentence_risks:
        return 0.0
    values = [sentence_risk.hrs for sentence_risk in sentence_risks]
    if reducer == "mean":
        return float(sum(values) / len(values))
    if reducer == "sum":
        return float(sum(values))
    return float(max(values))


def evaluate_scored_records(records: list[dict[str, Any]], *, reducer: str = "max") -> dict[str, float]:
    labels: list[int] = []
    scores: list[float] = []
    for record in records:
        label = record.get("label")
        sentence_risks = record.get("sentence_risks", [])
        if label is None or not sentence_risks:
            continue
        labels.append(int(label))
        scores.append(aggregate_record_score([_sentence_risk_from_dict(item) for item in sentence_risks], reducer=reducer))
    return evaluate_binary_scores(labels, scores)


def token_span_predictions(
    token_risks: list[TokenRisk],
    *,
    score_field: str = "semantic_rcv",
    threshold: float,
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    active_start = None
    active_end = None
    for token_risk in token_risks:
        score = getattr(token_risk, score_field)
        if score >= threshold:
            if active_start is None:
                active_start, active_end = token_risk.token_offset
            else:
                active_end = token_risk.token_offset[1]
        elif active_start is not None:
            spans.append((active_start, active_end))
            active_start = None
            active_end = None
    if active_start is not None:
        spans.append((active_start, active_end))
    return spans


def span_level_f1(predicted_spans: list[tuple[int, int]], gold_spans: list[tuple[int, int]]) -> dict[str, float]:
    if not predicted_spans and not gold_spans:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not predicted_spans:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    if not gold_spans:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    matched_pred = 0
    matched_gold = 0
    for predicted in predicted_spans:
        if any(span_overlap(predicted, gold) > 0 for gold in gold_spans):
            matched_pred += 1
    for gold in gold_spans:
        if any(span_overlap(gold, predicted) > 0 for predicted in predicted_spans):
            matched_gold += 1

    precision = matched_pred / len(predicted_spans)
    recall = matched_gold / len(gold_spans)
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def sentence_annotation_template_from_text(text: str) -> list[dict[str, Any]]:
    return [sentence_span.to_dict() for sentence_span in split_sentences(text)]


def _sentence_risk_from_dict(payload: dict[str, Any]) -> SentenceRisk:
    return SentenceRisk(
        sentence_index=payload["sentence_index"],
        text=payload["text"],
        char_start=payload["char_start"],
        char_end=payload["char_end"],
        token_indices=list(payload["token_indices"]),
        fact_token_indices=list(payload.get("fact_token_indices", [])),
        mean_mc=float(payload["mean_mc"]),
        mean_entropy=float(payload["mean_entropy"]),
        mean_margin=float(payload["mean_margin"]),
        mean_rcv=float(payload["mean_rcv"]),
        mean_srcv=float(payload["mean_srcv"]),
        cov_mc_srcv=float(payload["cov_mc_srcv"]),
        hrs=float(payload["hrs"]),
        component_scores=dict(payload.get("component_scores", {})),
        z_components=dict(payload.get("z_components", {})),
        baseline_scores=dict(payload.get("baseline_scores", {})),
        label=payload.get("label"),
    )
