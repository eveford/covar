from __future__ import annotations

from typing import Any

import numpy as np

from covar.math_utils import entropy_from_probs, softmax_np, topk_indices_desc


def compute_semantic_weights_from_matrix(
    embedding_matrix: np.ndarray,
    topk_token_ids: list[int] | np.ndarray,
    *,
    normalize_embeddings: bool = True,
    eps: float = 1e-12,
) -> np.ndarray:
    token_ids = np.asarray(topk_token_ids, dtype=np.int64)
    if token_ids.size <= 1:
        return np.zeros((0,), dtype=np.float64)

    rows = np.asarray(embedding_matrix[token_ids], dtype=np.float64)
    anchor = rows[0]
    contenders = rows[1:]

    if normalize_embeddings:
        anchor_norm = max(np.linalg.norm(anchor), eps)
        contender_norms = np.linalg.norm(contenders, axis=1)
        cosine = (contenders @ anchor) / (np.maximum(contender_norms, eps) * anchor_norm)
    else:
        anchor_norm = max(np.linalg.norm(anchor), eps)
        contender_norms = np.linalg.norm(contenders, axis=1)
        cosine = (contenders @ anchor) / (np.maximum(contender_norms, eps) * anchor_norm)

    cosine = np.clip(cosine, -1.0, 1.0)
    weights = (1.0 - cosine) / 2.0
    return np.clip(weights, 0.0, 1.0)


def _residual_statistics(topk_probs: np.ndarray, semantic_weights: np.ndarray) -> dict[str, float]:
    residual_probs = topk_probs[1:]
    if residual_probs.size == 0:
        return {
            "residual_mean": 0.0,
            "vanilla_rcv": 0.0,
            "semantic_rcv": 0.0,
            "mean_semantic_weight": 0.0,
            "contradiction_mass": 0.0,
        }

    residual_mean = float(residual_probs.mean())
    deltas = residual_probs - residual_mean
    vanilla_rcv = float(np.mean(deltas**2))

    if semantic_weights.size == 0:
        semantic_rcv = 0.0
        mean_semantic_weight = 0.0
        contradiction_mass = 0.0
    else:
        # Align with idea.md: average the weighted residual variance over the
        # truncated residual set instead of renormalizing by the weight sum.
        semantic_rcv = float(np.mean(semantic_weights * (deltas**2)))
        mean_semantic_weight = float(np.mean(semantic_weights))
        contradiction_mass = float(np.sum(semantic_weights * residual_probs))

    return {
        "residual_mean": residual_mean,
        "vanilla_rcv": vanilla_rcv,
        "semantic_rcv": semantic_rcv,
        "mean_semantic_weight": mean_semantic_weight,
        "contradiction_mass": contradiction_mass,
    }


def compute_step_features_from_logits_np(
    logits: np.ndarray,
    embedding_matrix: np.ndarray,
    *,
    top_k: int = 10,
    normalize_embeddings: bool = True,
    eps: float = 1e-12,
) -> dict[str, Any]:
    logits = np.asarray(logits, dtype=np.float64)
    topk_ids = topk_indices_desc(logits, top_k)
    topk_logits = logits[topk_ids]
    probs = softmax_np(logits)
    # idea.md defines SRCV on the truncated Top-K local distribution.
    topk_probs = softmax_np(topk_logits)
    semantic_weights = compute_semantic_weights_from_matrix(
        embedding_matrix,
        topk_ids,
        normalize_embeddings=normalize_embeddings,
        eps=eps,
    )
    residual_stats = _residual_statistics(topk_probs, semantic_weights)
    return {
        "argmax_token_id": int(topk_ids[0]),
        "mc": float(probs[topk_ids[0]]),
        "entropy": entropy_from_probs(probs, eps=eps),
        "margin": float(probs[topk_ids[0]] - probs[topk_ids[1]]) if topk_ids.size >= 2 else 0.0,
        "topk_token_ids": [int(item) for item in topk_ids.tolist()],
        "topk_logits": [float(item) for item in topk_logits.tolist()],
        "topk_probs": [float(item) for item in topk_probs.tolist()],
        "semantic_weights": [float(item) for item in semantic_weights.tolist()],
        **residual_stats,
    }


def compute_step_features_from_logits(
    logits: Any,
    embedding_matrix: Any,
    *,
    top_k: int = 10,
    normalize_embeddings: bool = True,
    eps: float = 1e-12,
) -> dict[str, Any]:
    if hasattr(logits, "detach"):
        logits_np = logits.detach().float().cpu().numpy()
    else:
        logits_np = np.asarray(logits, dtype=np.float64)

    if hasattr(embedding_matrix, "detach"):
        matrix_np = embedding_matrix.detach().float().cpu().numpy()
    else:
        matrix_np = np.asarray(embedding_matrix, dtype=np.float64)

    return compute_step_features_from_logits_np(
        logits_np,
        matrix_np,
        top_k=top_k,
        normalize_embeddings=normalize_embeddings,
        eps=eps,
    )
