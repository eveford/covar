from covar.calibration import LogisticRiskHead, SentenceRiskScorer
from covar.types import GenerationStepTrace, GenerationTrace


def _trace() -> GenerationTrace:
    steps = [
        GenerationStepTrace(
            step_index=0,
            argmax_token_id=0,
            argmax_token_text="Paris ",
            chosen_token_id=0,
            chosen_token_text="Paris ",
            chosen_token_offset=(0, 6),
            mc=0.92,
            chosen_prob=0.92,
            entropy=0.15,
            margin=0.7,
            residual_mean=0.05,
            vanilla_rcv=0.01,
            semantic_rcv=0.01,
            mean_semantic_weight=0.1,
            contradiction_mass=0.01,
            topk_token_ids=[0, 1, 2],
            topk_tokens=["Paris", "Lyon", "London"],
            topk_logits=[3.0, 1.0, 0.5],
            topk_probs=[0.92, 0.05, 0.03],
            semantic_weights=[0.1, 0.8],
        ),
        GenerationStepTrace(
            step_index=1,
            argmax_token_id=1,
            argmax_token_text="is ",
            chosen_token_id=1,
            chosen_token_text="is ",
            chosen_token_offset=(6, 9),
            mc=0.85,
            chosen_prob=0.85,
            entropy=0.20,
            margin=0.5,
            residual_mean=0.07,
            vanilla_rcv=0.02,
            semantic_rcv=0.02,
            mean_semantic_weight=0.2,
            contradiction_mass=0.02,
            topk_token_ids=[1, 2, 3],
            topk_tokens=["is", "was", "are"],
            topk_logits=[2.0, 1.0, 0.5],
            topk_probs=[0.85, 0.10, 0.05],
            semantic_weights=[0.2, 0.3],
        ),
        GenerationStepTrace(
            step_index=2,
            argmax_token_id=2,
            argmax_token_text="in ",
            chosen_token_id=2,
            chosen_token_text="in ",
            chosen_token_offset=(9, 12),
            mc=0.80,
            chosen_prob=0.80,
            entropy=0.30,
            margin=0.4,
            residual_mean=0.08,
            vanilla_rcv=0.03,
            semantic_rcv=0.03,
            mean_semantic_weight=0.2,
            contradiction_mass=0.03,
            topk_token_ids=[2, 3, 4],
            topk_tokens=["in", "at", "near"],
            topk_logits=[2.0, 0.8, 0.5],
            topk_probs=[0.80, 0.12, 0.08],
            semantic_weights=[0.2, 0.4],
        ),
        GenerationStepTrace(
            step_index=3,
            argmax_token_id=3,
            argmax_token_text="France. ",
            chosen_token_id=3,
            chosen_token_text="France. ",
            chosen_token_offset=(12, 20),
            mc=0.78,
            chosen_prob=0.78,
            entropy=0.35,
            margin=0.3,
            residual_mean=0.10,
            vanilla_rcv=0.04,
            semantic_rcv=0.04,
            mean_semantic_weight=0.3,
            contradiction_mass=0.03,
            topk_token_ids=[3, 4, 5],
            topk_tokens=["France", "Germany", "Spain"],
            topk_logits=[2.0, 1.2, 0.9],
            topk_probs=[0.78, 0.15, 0.07],
            semantic_weights=[0.1, 0.9],
        ),
        GenerationStepTrace(
            step_index=4,
            argmax_token_id=4,
            argmax_token_text="London ",
            chosen_token_id=4,
            chosen_token_text="London ",
            chosen_token_offset=(20, 27),
            mc=0.60,
            chosen_prob=0.60,
            entropy=0.90,
            margin=0.10,
            residual_mean=0.20,
            vanilla_rcv=0.10,
            semantic_rcv=0.25,
            mean_semantic_weight=0.8,
            contradiction_mass=0.20,
            topk_token_ids=[4, 5, 6],
            topk_tokens=["London", "Paris", "Rome"],
            topk_logits=[1.0, 0.95, 0.9],
            topk_probs=[0.60, 0.22, 0.18],
            semantic_weights=[0.9, 0.8],
        ),
        GenerationStepTrace(
            step_index=5,
            argmax_token_id=5,
            argmax_token_text="is ",
            chosen_token_id=5,
            chosen_token_text="is ",
            chosen_token_offset=(27, 30),
            mc=0.55,
            chosen_prob=0.55,
            entropy=1.00,
            margin=0.05,
            residual_mean=0.22,
            vanilla_rcv=0.11,
            semantic_rcv=0.30,
            mean_semantic_weight=0.8,
            contradiction_mass=0.22,
            topk_token_ids=[5, 6, 7],
            topk_tokens=["is", "was", "are"],
            topk_logits=[0.9, 0.85, 0.83],
            topk_probs=[0.55, 0.25, 0.20],
            semantic_weights=[0.7, 0.8],
        ),
        GenerationStepTrace(
            step_index=6,
            argmax_token_id=6,
            argmax_token_text="the ",
            chosen_token_id=6,
            chosen_token_text="the ",
            chosen_token_offset=(30, 34),
            mc=0.52,
            chosen_prob=0.52,
            entropy=1.10,
            margin=0.04,
            residual_mean=0.22,
            vanilla_rcv=0.10,
            semantic_rcv=0.28,
            mean_semantic_weight=0.7,
            contradiction_mass=0.21,
            topk_token_ids=[6, 7, 8],
            topk_tokens=["the", "a", "its"],
            topk_logits=[0.8, 0.76, 0.74],
            topk_probs=[0.52, 0.25, 0.23],
            semantic_weights=[0.5, 0.6],
        ),
        GenerationStepTrace(
            step_index=7,
            argmax_token_id=7,
            argmax_token_text="capital ",
            chosen_token_id=7,
            chosen_token_text="capital ",
            chosen_token_offset=(34, 42),
            mc=0.50,
            chosen_prob=0.50,
            entropy=1.20,
            margin=0.03,
            residual_mean=0.23,
            vanilla_rcv=0.12,
            semantic_rcv=0.27,
            mean_semantic_weight=0.6,
            contradiction_mass=0.20,
            topk_token_ids=[7, 8, 9],
            topk_tokens=["capital", "city", "country"],
            topk_logits=[0.7, 0.68, 0.66],
            topk_probs=[0.50, 0.27, 0.23],
            semantic_weights=[0.5, 0.9],
        ),
        GenerationStepTrace(
            step_index=8,
            argmax_token_id=8,
            argmax_token_text="of ",
            chosen_token_id=8,
            chosen_token_text="of ",
            chosen_token_offset=(42, 45),
            mc=0.49,
            chosen_prob=0.49,
            entropy=1.22,
            margin=0.03,
            residual_mean=0.24,
            vanilla_rcv=0.12,
            semantic_rcv=0.29,
            mean_semantic_weight=0.7,
            contradiction_mass=0.21,
            topk_token_ids=[8, 9, 10],
            topk_tokens=["of", "for", "in"],
            topk_logits=[0.7, 0.68, 0.66],
            topk_probs=[0.49, 0.28, 0.23],
            semantic_weights=[0.6, 0.6],
        ),
        GenerationStepTrace(
            step_index=9,
            argmax_token_id=9,
            argmax_token_text="England.",
            chosen_token_id=9,
            chosen_token_text="England.",
            chosen_token_offset=(45, 53),
            mc=0.45,
            chosen_prob=0.45,
            entropy=1.25,
            margin=0.02,
            residual_mean=0.25,
            vanilla_rcv=0.13,
            semantic_rcv=0.35,
            mean_semantic_weight=0.9,
            contradiction_mass=0.24,
            topk_token_ids=[9, 10, 11],
            topk_tokens=["England", "France", "Britain"],
            topk_logits=[0.65, 0.64, 0.63],
            topk_probs=[0.45, 0.30, 0.25],
            semantic_weights=[0.95, 0.85],
        ),
    ]
    return GenerationTrace(
        model_name="dummy",
        prompt="Where is Paris?",
        generated_text="Paris is in France. London is the capital of England.",
        prompt_token_ids=[1, 2, 3],
        steps=steps,
    )


def test_sentence_risk_scorer_orders_riskier_sentence_higher():
    scorer = SentenceRiskScorer()
    _, _, sentence_risks = scorer.score_trace(_trace())
    assert len(sentence_risks) == 2
    assert sentence_risks[1].hrs > sentence_risks[0].hrs
    assert sentence_risks[0].component_scores["confidence_risk"] == 1.0 - sentence_risks[0].mean_mc
    assert sentence_risks[0].z_components["alpha"] > 0.0
    assert sentence_risks[0].z_components["beta"] > 0.0


def test_sentence_risk_uses_confidence_plus_calibrated_srcv_and_cov():
    scorer = SentenceRiskScorer()
    _, _, sentence_risks = scorer.score_trace(_trace())
    first = sentence_risks[0]
    expected = (
        first.component_scores["confidence_risk"]
        + first.component_scores["weighted_mean_srcv"]
        + first.component_scores["weighted_cov_mc_srcv"]
    )
    assert first.hrs == expected


def test_sentence_risk_matches_paper_aligned_signed_v_sem_form():
    scorer = SentenceRiskScorer()
    _, _, sentence_risks = scorer.score_trace(_trace())
    first = sentence_risks[0]
    alpha = first.z_components["alpha"]
    beta = first.z_components["beta"]
    paper_aligned = (
        first.component_scores["confidence_risk"]
        - alpha * first.component_scores["mean_v_sem"]
        - beta * first.component_scores["cov_mc_v_sem"]
    )
    assert first.hrs == paper_aligned


def test_sentence_risk_scorer_allows_manual_alpha_beta_override():
    scorer = SentenceRiskScorer(alpha_override=2.0, beta_override=3.0)
    _, _, sentence_risks = scorer.score_trace(_trace())
    first = sentence_risks[0]
    expected = (
        first.component_scores["confidence_risk"]
        + 2.0 * first.component_scores["mean_srcv"]
        + 3.0 * first.component_scores["cov_mc_srcv"]
    )
    assert first.hrs == expected
    assert first.z_components["alpha"] == 2.0
    assert first.z_components["beta"] == 3.0


def test_logistic_risk_head_trains_on_sentence_features():
    scorer = SentenceRiskScorer()
    _, _, sentence_risks = scorer.score_trace(_trace())
    head = LogisticRiskHead()
    head.fit(sentence_risks, [0, 1])
    scores = head.predict_scores(sentence_risks)
    assert len(scores) == 2
    assert scores[1] > scores[0]
