from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable

from covar.dataclass_compat import dataclass
from covar.text_features import split_sentences
from covar.types import SentenceRisk
from covar.utils import safe_mean


def cheap_sentence_baselines(sentence_risks: list[SentenceRisk]) -> dict[str, list[float]]:
    return {
        "maxprob": [sentence_risk.baseline_scores.get("maxprob", 1.0 - sentence_risk.mean_mc) for sentence_risk in sentence_risks],
        "entropy": [sentence_risk.baseline_scores.get("entropy", sentence_risk.mean_entropy) for sentence_risk in sentence_risks],
        "margin": [sentence_risk.baseline_scores.get("margin", 1.0 - sentence_risk.mean_margin) for sentence_risk in sentence_risks],
        "vanilla_rcv": [sentence_risk.baseline_scores.get("vanilla_rcv", sentence_risk.mean_rcv) for sentence_risk in sentence_risks],
        "semantic_rcv": [sentence_risk.baseline_scores.get("semantic_rcv", sentence_risk.mean_srcv) for sentence_risk in sentence_risks],
    }


def _normalize_text(text: str) -> str:
    lowered = text.lower().strip()
    return re.sub(r"\s+", " ", lowered)


class JaccardSimilarity:
    def score(self, left: str, right: str) -> float:
        left_tokens = set(_normalize_text(left).split())
        right_tokens = set(_normalize_text(right).split())
        if not left_tokens and not right_tokens:
            return 1.0
        if not left_tokens or not right_tokens:
            return 0.0
        return float(len(left_tokens & right_tokens) / len(left_tokens | right_tokens))


@dataclass(slots=True)
class SelfCheckGPTBaseline:
    sample_fn: Callable[[str, int, float], list[str]]
    similarity_backend: JaccardSimilarity = JaccardSimilarity()
    num_samples: int = 8
    temperature: float = 0.8

    def score_response(self, prompt: str, response: str) -> dict[str, object]:
        samples = self.sample_fn(prompt, self.num_samples, self.temperature)
        target_sentences = [span.text for span in split_sentences(response)]
        sentence_scores: list[float] = []
        for sentence in target_sentences:
            sample_scores: list[float] = []
            for sample in samples:
                sample_sentences = [span.text for span in split_sentences(sample)] or [sample]
                max_similarity = max(self.similarity_backend.score(sentence, sample_sentence) for sample_sentence in sample_sentences)
                sample_scores.append(1.0 - max_similarity)
            sentence_scores.append(safe_mean(sample_scores))
        return {
            "response_score": safe_mean(sentence_scores),
            "sentence_scores": sentence_scores,
            "samples": samples,
        }


class ExactMatchClusterer:
    def cluster(self, texts: list[str]) -> list[list[str]]:
        buckets: dict[str, list[str]] = {}
        for text in texts:
            buckets.setdefault(_normalize_text(text), []).append(text)
        return list(buckets.values())


@dataclass(slots=True)
class SemanticEntropyBaseline:
    sample_fn: Callable[[str, int, float], list[str]]
    clusterer: ExactMatchClusterer = ExactMatchClusterer()
    num_samples: int = 8
    temperature: float = 0.8

    def score_prompt(self, prompt: str, *, candidate_response: str | None = None) -> dict[str, object]:
        samples = self.sample_fn(prompt, self.num_samples, self.temperature)
        clusters = self.clusterer.cluster(samples)
        counts = Counter(_normalize_text(cluster[0]) for cluster in clusters)
        total = sum(counts.values()) or 1
        probs = [count / total for count in counts.values()]
        entropy = -sum(prob * math.log(prob) for prob in probs if prob > 0)
        candidate_cluster_prob = None
        if candidate_response is not None:
            candidate_cluster_prob = counts.get(_normalize_text(candidate_response), 0) / total
        return {
            "semantic_entropy": float(entropy),
            "candidate_cluster_prob": candidate_cluster_prob,
            "clusters": clusters,
            "samples": samples,
        }
