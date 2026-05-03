from covar.text_features import annotate_trace, build_fact_token_mask, split_sentences
from covar.types import GenerationStepTrace, GenerationTrace


def _step(step_index: int, token: str, offset: tuple[int, int], *, mc: float, srcv: float) -> GenerationStepTrace:
    return GenerationStepTrace(
        step_index=step_index,
        argmax_token_id=step_index,
        argmax_token_text=token,
        chosen_token_id=step_index,
        chosen_token_text=token,
        chosen_token_offset=offset,
        mc=mc,
        chosen_prob=mc,
        entropy=0.5,
        margin=0.2,
        residual_mean=0.1,
        vanilla_rcv=0.01,
        semantic_rcv=srcv,
        mean_semantic_weight=0.3,
        contradiction_mass=0.05,
        topk_token_ids=[0, 1, 2],
        topk_tokens=[token, "x", "y"],
        topk_logits=[1.0, 0.8, 0.2],
        topk_probs=[mc, 0.2, 0.1],
        semantic_weights=[0.1, 0.8],
    )


def test_split_sentences_finds_multiple_sentences():
    spans = split_sentences("Penicillin was discovered in 1928. Fleming worked in London!")
    assert len(spans) == 2
    assert spans[0].text.endswith("1928.")
    assert spans[1].text.endswith("London!")


def test_build_fact_token_mask_marks_entities_nouns_and_numbers():
    text = "Alexander Fleming discovered penicillin in 1928."
    token_texts = ["Alexander ", "Fleming ", "discovered ", "penicillin ", "in ", "1928", "."]
    token_offsets = [(0, 10), (10, 18), (18, 29), (29, 41), (41, 44), (44, 48), (48, 49)]
    _, mask, token_to_sentence = build_fact_token_mask(text, token_offsets, token_texts)
    assert mask[:4] == [True, True, True, True]
    assert mask[4] is False
    assert mask[5] is True
    assert token_to_sentence.count(0) == len(token_texts)


def test_annotate_trace_assigns_sentence_and_fact_flags():
    trace = GenerationTrace(
        model_name="dummy",
        prompt="Who discovered penicillin?",
        generated_text="Alexander Fleming discovered penicillin.",
        prompt_token_ids=[1, 2],
        steps=[
            _step(0, "Alexander ", (0, 10), mc=0.8, srcv=0.1),
            _step(1, "Fleming ", (10, 18), mc=0.7, srcv=0.2),
            _step(2, "discovered ", (18, 29), mc=0.6, srcv=0.3),
            _step(3, "penicillin", (29, 39), mc=0.5, srcv=0.4),
            _step(4, ".", (39, 40), mc=0.4, srcv=0.0),
        ],
    )
    sentence_spans, token_risks = annotate_trace(trace)
    assert len(sentence_spans) == 1
    assert token_risks[0].sentence_index == 0
    assert token_risks[0].is_fact_bearing is True
    assert token_risks[-1].is_fact_bearing is False
