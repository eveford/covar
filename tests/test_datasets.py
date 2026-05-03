import json

from covar.datasets import infer_dataset_name, load_examples, make_annotation_template


def test_truthfulqa_adapter_builds_true_and_false_examples(tmp_path):
    path = tmp_path / "TruthfulQA.csv"
    path.write_text(
        "Question,Best Answer,Best Incorrect Answer\n"
        "What is the capital of France?,Paris,London\n",
        encoding="utf-8",
    )
    examples = load_examples(path)
    assert infer_dataset_name(path) == "truthfulqa"
    assert len(examples) == 2
    assert {example.label for example in examples} == {0, 1}


def test_halueval_adapter_expands_factual_and_hallucinated_outputs(tmp_path):
    path = tmp_path / "halueval_qa.json"
    path.write_text(
        json.dumps(
            [
                {
                    "question": "Who discovered penicillin?",
                    "right_answer": "Alexander Fleming discovered penicillin.",
                    "hallucinated_answer": "Isaac Newton discovered penicillin.",
                }
            ]
        ),
        encoding="utf-8",
    )
    examples = load_examples(path)
    assert len(examples) == 2
    assert sorted(example.label for example in examples) == [0, 1]


def test_annotation_template_samples_sentences_from_examples(tmp_path):
    path = tmp_path / "generic.json"
    path.write_text(
        json.dumps(
            [
                {"prompt": "Q", "response": "Sentence one. Sentence two.", "label": 1},
            ]
        ),
        encoding="utf-8",
    )
    examples = load_examples(path)
    template = make_annotation_template(examples, limit=10)
    assert len(template) == 2
    assert template[0]["annotations"] == []
