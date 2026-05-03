import math

import numpy as np

from covar.metrics import compute_semantic_weights_from_matrix, compute_step_features_from_logits_np


def test_semantic_weights_downweight_near_synonyms():
    embedding_matrix = np.array(
        [
            [1.0, 0.0],
            [0.99, 0.01],
            [-1.0, 0.0],
        ]
    )
    weights = compute_semantic_weights_from_matrix(embedding_matrix, [0, 1, 2])
    assert len(weights) == 2
    assert weights[0] < weights[1]
    assert 0.0 <= weights[0] <= 1.0
    assert 0.0 <= weights[1] <= 1.0


def test_compute_step_features_is_stable_for_uniform_logits():
    logits = np.zeros(5, dtype=np.float64)
    embedding_matrix = np.eye(5, dtype=np.float64)
    features = compute_step_features_from_logits_np(logits, embedding_matrix, top_k=3)
    assert features["mc"] > 0.0
    assert features["entropy"] > 0.0
    assert math.isfinite(features["semantic_rcv"])
    assert math.isfinite(features["vanilla_rcv"])


def test_semantic_rcv_differs_from_vanilla_rcv_when_weights_are_nonuniform():
    logits = np.array([3.0, 2.4, 2.3, -5.0], dtype=np.float64)
    embedding_matrix = np.array(
        [
            [1.0, 0.0],
            [0.95, 0.05],
            [-1.0, 0.0],
            [0.0, 1.0],
        ]
    )
    features = compute_step_features_from_logits_np(logits, embedding_matrix, top_k=3)
    assert features["semantic_rcv"] != features["vanilla_rcv"]
    assert features["mean_semantic_weight"] > 0.0


def test_semantic_rcv_matches_idea_md_truncated_formula():
    logits = np.array([3.0, 2.4, 2.3, -5.0], dtype=np.float64)
    embedding_matrix = np.array(
        [
            [1.0, 0.0],
            [0.95, 0.05],
            [-1.0, 0.0],
            [0.0, 1.0],
        ]
    )

    features = compute_step_features_from_logits_np(logits, embedding_matrix, top_k=3)

    topk_logits = np.array(features["topk_logits"], dtype=np.float64)
    topk_probs = np.exp(topk_logits - np.max(topk_logits))
    topk_probs = topk_probs / topk_probs.sum()
    residual_probs = topk_probs[1:]
    residual_mean = residual_probs.mean()
    deltas = residual_probs - residual_mean
    weights = np.array(features["semantic_weights"], dtype=np.float64)

    expected_vanilla_rcv = float(np.mean(deltas**2))
    expected_semantic_rcv = float(np.mean(weights * (deltas**2)))

    assert math.isclose(sum(features["topk_probs"]), 1.0, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(features["residual_mean"], float(residual_mean), rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(features["vanilla_rcv"], expected_vanilla_rcv, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(features["semantic_rcv"], expected_semantic_rcv, rel_tol=1e-9, abs_tol=1e-9)
