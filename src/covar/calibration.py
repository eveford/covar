from __future__ import annotations

from typing import Iterable

from covar.dataclass_compat import dataclass
from covar.math_utils import covariance, zscore_value
from covar.text_features import annotate_trace, group_token_indices_by_sentence
from covar.types import GenerationTrace, SentenceRisk, SentenceSpan, TokenRisk
from covar.utils import safe_mean, stable_std


@dataclass(slots=True)
class CalibrationStats:
    confidence_risk_mean: float
    confidence_risk_std: float
    mean_srcv_mean: float
    mean_srcv_std: float
    cov_mc_srcv_mean: float
    cov_mc_srcv_std: float
    alpha: float
    beta: float

    @classmethod
    def fit(cls, rows: Iterable[dict[str, float]]) -> "CalibrationStats":
        row_list = list(rows)
        confidence_risk_values = [row["confidence_risk"] for row in row_list]
        mean_srcv_values = [row["mean_srcv"] for row in row_list]
        cov_values = [row["cov_mc_srcv"] for row in row_list]
        confidence_risk_std = stable_std(confidence_risk_values)
        mean_srcv_std = stable_std(mean_srcv_values)
        cov_std = stable_std(cov_values)
        return cls(
            confidence_risk_mean=safe_mean(confidence_risk_values),
            confidence_risk_std=confidence_risk_std,
            mean_srcv_mean=safe_mean(mean_srcv_values),
            mean_srcv_std=mean_srcv_std,
            cov_mc_srcv_mean=safe_mean(cov_values),
            cov_mc_srcv_std=cov_std,
            alpha=confidence_risk_std / mean_srcv_std,
            beta=confidence_risk_std / cov_std,
        )


def _sentence_feature_row(tokens: list[TokenRisk]) -> dict[str, float]:
    mean_mc = safe_mean([token.mc for token in tokens])
    mean_entropy = safe_mean([token.entropy for token in tokens])
    mean_margin = safe_mean([token.margin for token in tokens])
    mean_rcv = safe_mean([token.vanilla_rcv for token in tokens])
    mean_srcv = safe_mean([token.semantic_rcv for token in tokens])
    cov_mc_srcv = covariance([token.mc for token in tokens], [token.semantic_rcv for token in tokens])
    # The paper-aligned signed semantic dispersion is v_sem = -srcv. We keep
    # mean_srcv/cov_mc_srcv in the risk direction so that larger values always
    # indicate higher hallucination risk.
    mean_v_sem = -mean_srcv
    cov_mc_v_sem = -cov_mc_srcv
    return {
        "mean_mc": mean_mc,
        "confidence_risk": 1.0 - mean_mc,
        "mean_entropy": mean_entropy,
        "mean_margin": mean_margin,
        "mean_rcv": mean_rcv,
        "mean_srcv": mean_srcv,
        "mean_v_sem": mean_v_sem,
        "cov_mc_srcv": cov_mc_srcv,
        "cov_mc_v_sem": cov_mc_v_sem,
    }


def collect_sentence_feature_rows(
    sentence_spans: list[SentenceSpan],
    token_risks: list[TokenRisk],
) -> list[tuple[SentenceSpan, list[int], list[int], dict[str, float]]]:
    token_groups = group_token_indices_by_sentence(token_risks)
    rows: list[tuple[SentenceSpan, list[int], list[int], dict[str, float]]] = []

    for sentence_span in sentence_spans:
        token_indices = token_groups.get(sentence_span.sentence_index, [])
        if not token_indices:
            continue
        fact_token_indices = [index for index in token_indices if token_risks[index].is_fact_bearing]
        active_indices = fact_token_indices or token_indices
        active_tokens = [token_risks[index] for index in active_indices]
        rows.append((sentence_span, token_indices, fact_token_indices, _sentence_feature_row(active_tokens)))
    return rows


class SentenceRiskScorer:
    def __init__(
        self,
        calibration: CalibrationStats | None = None,
        *,
        alpha_override: float | None = None,
        beta_override: float | None = None,
    ):
        self.calibration = calibration
        self.alpha_override = alpha_override
        self.beta_override = beta_override

    def _effective_calibration(self, calibration: CalibrationStats) -> CalibrationStats:
        alpha = calibration.alpha if self.alpha_override is None else float(self.alpha_override)
        beta = calibration.beta if self.beta_override is None else float(self.beta_override)
        if alpha == calibration.alpha and beta == calibration.beta:
            return calibration
        return CalibrationStats(
            confidence_risk_mean=calibration.confidence_risk_mean,
            confidence_risk_std=calibration.confidence_risk_std,
            mean_srcv_mean=calibration.mean_srcv_mean,
            mean_srcv_std=calibration.mean_srcv_std,
            cov_mc_srcv_mean=calibration.cov_mc_srcv_mean,
            cov_mc_srcv_std=calibration.cov_mc_srcv_std,
            alpha=alpha,
            beta=beta,
        )

    def fit(
        self,
        traces: Iterable[GenerationTrace] | None = None,
        *,
        token_batches: Iterable[tuple[list[SentenceSpan], list[TokenRisk]]] | None = None,
    ) -> CalibrationStats:
        rows: list[dict[str, float]] = []
        if traces is not None:
            for trace in traces:
                sentence_spans, token_risks = annotate_trace(trace)
                rows.extend(row for _, _, _, row in collect_sentence_feature_rows(sentence_spans, token_risks))
        if token_batches is not None:
            for sentence_spans, token_risks in token_batches:
                rows.extend(row for _, _, _, row in collect_sentence_feature_rows(sentence_spans, token_risks))
        self.calibration = CalibrationStats.fit(rows)
        return self.calibration

    def score_trace(self, trace: GenerationTrace) -> tuple[list[SentenceSpan], list[TokenRisk], list[SentenceRisk]]:
        sentence_spans, token_risks = annotate_trace(trace)
        sentence_risks = self.score_token_risks(sentence_spans, token_risks)
        return sentence_spans, token_risks, sentence_risks

    def score_token_risks(self, sentence_spans: list[SentenceSpan], token_risks: list[TokenRisk]) -> list[SentenceRisk]:
        rows = collect_sentence_feature_rows(sentence_spans, token_risks)
        if not rows:
            return []

        base_calibration = self.calibration or CalibrationStats.fit(row for _, _, _, row in rows)
        calibration = self._effective_calibration(base_calibration)
        sentence_risks: list[SentenceRisk] = []
        for sentence_span, token_indices, fact_token_indices, row in rows:
            confidence_risk = row["confidence_risk"]
            weighted_mean_srcv = calibration.alpha * row["mean_srcv"]
            weighted_cov = calibration.beta * row["cov_mc_srcv"]
            # Risk-oriented HRS:
            #   HRS = (1 - mean(g)) + alpha * mean(srcv) + beta * Cov(g, srcv)
            # This is equivalent to the paper-aligned signed form
            #   HRS = (1 - mean(g)) - alpha * mean(v_sem) - beta * Cov(g, v_sem)
            # because v_sem = -srcv.
            hrs = confidence_risk + weighted_mean_srcv + weighted_cov
            sentence_risks.append(
                SentenceRisk(
                    sentence_index=sentence_span.sentence_index,
                    text=sentence_span.text,
                    char_start=sentence_span.char_start,
                    char_end=sentence_span.char_end,
                    token_indices=token_indices,
                    fact_token_indices=fact_token_indices,
                    mean_mc=row["mean_mc"],
                    mean_entropy=row["mean_entropy"],
                    mean_margin=row["mean_margin"],
                    mean_rcv=row["mean_rcv"],
                    mean_srcv=row["mean_srcv"],
                    cov_mc_srcv=row["cov_mc_srcv"],
                    hrs=hrs,
                    component_scores={
                        "mean_mc": row["mean_mc"],
                        "confidence_risk": confidence_risk,
                        "mean_srcv": row["mean_srcv"],
                        "mean_v_sem": row["mean_v_sem"],
                        "cov_mc_srcv": row["cov_mc_srcv"],
                        "cov_mc_v_sem": row["cov_mc_v_sem"],
                        "weighted_mean_srcv": weighted_mean_srcv,
                        "weighted_cov_mc_srcv": weighted_cov,
                    },
                    z_components={
                        "confidence_risk": zscore_value(
                            confidence_risk,
                            calibration.confidence_risk_mean,
                            calibration.confidence_risk_std,
                        ),
                        "mean_srcv": zscore_value(row["mean_srcv"], calibration.mean_srcv_mean, calibration.mean_srcv_std),
                        "cov_mc_srcv": zscore_value(row["cov_mc_srcv"], calibration.cov_mc_srcv_mean, calibration.cov_mc_srcv_std),
                        "alpha": calibration.alpha,
                        "beta": calibration.beta,
                    },
                    baseline_scores={
                        "maxprob": 1.0 - row["mean_mc"],
                        "entropy": row["mean_entropy"],
                        "margin": 1.0 - row["mean_margin"],
                        "vanilla_rcv": row["mean_rcv"],
                        "semantic_rcv": row["mean_srcv"],
                    },
                )
            )
        return sentence_risks


class LogisticRiskHead:
    def __init__(self) -> None:
        self._model = None

    def fit(self, sentence_risks: list[SentenceRisk], labels: list[int]) -> None:
        from sklearn.linear_model import LogisticRegression

        if len(sentence_risks) != len(labels):
            raise ValueError("sentence_risks and labels must have the same length.")
        matrix = [
            [
                sentence_risk.component_scores.get("confidence_risk", 1.0 - sentence_risk.mean_mc),
                sentence_risk.component_scores.get("mean_srcv", sentence_risk.mean_srcv),
                sentence_risk.component_scores.get("cov_mc_srcv", sentence_risk.cov_mc_srcv),
            ]
            for sentence_risk in sentence_risks
        ]
        self._model = LogisticRegression(max_iter=1000)
        self._model.fit(matrix, labels)

    def predict_scores(self, sentence_risks: list[SentenceRisk]) -> list[float]:
        if self._model is None:
            raise RuntimeError("LogisticRiskHead must be fit before prediction.")
        matrix = [
            [
                sentence_risk.component_scores.get("confidence_risk", 1.0 - sentence_risk.mean_mc),
                sentence_risk.component_scores.get("mean_srcv", sentence_risk.mean_srcv),
                sentence_risk.component_scores.get("cov_mc_srcv", sentence_risk.cov_mc_srcv),
            ]
            for sentence_risk in sentence_risks
        ]
        return [float(score) for score in self._model.predict_proba(matrix)[:, 1].tolist()]
