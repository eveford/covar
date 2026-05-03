from __future__ import annotations

import math

import numpy as np


def softmax_np(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - np.max(logits)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum()


def entropy_from_probs(probs: np.ndarray, eps: float = 1e-12) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    masked = np.clip(probs, eps, 1.0)
    return float(-np.sum(masked * np.log(masked)))


def covariance(values_a: list[float] | np.ndarray, values_b: list[float] | np.ndarray) -> float:
    array_a = np.asarray(values_a, dtype=np.float64)
    array_b = np.asarray(values_b, dtype=np.float64)
    if array_a.size == 0 or array_b.size == 0 or array_a.size != array_b.size:
        return 0.0
    mean_a = array_a.mean()
    mean_b = array_b.mean()
    return float(np.mean((array_a - mean_a) * (array_b - mean_b)))


def topk_indices_desc(logits: np.ndarray, k: int) -> np.ndarray:
    logits = np.asarray(logits)
    k = max(1, min(int(k), logits.shape[-1]))
    if k == logits.shape[-1]:
        return np.argsort(logits)[::-1]
    partition = np.argpartition(logits, -k)[-k:]
    return partition[np.argsort(logits[partition])[::-1]]


def zscore_value(value: float, mean: float, std: float) -> float:
    if not math.isfinite(std) or std <= 1e-8:
        return 0.0
    return float((value - mean) / std)
