from __future__ import annotations

import csv
import json
from dataclasses import field
from pathlib import Path
from typing import Any, Iterable

from covar.dataclass_compat import dataclass
from covar.text_features import split_sentences


@dataclass(slots=True)
class HallucinationExample:
    example_id: str
    dataset: str
    prompt: str | None
    response: str | None
    label: int | None
    references: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "dataset": self.dataset,
            "prompt": self.prompt,
            "response": self.response,
            "label": self.label,
            "references": self.references,
            "metadata": self.metadata,
        }


def _canonical_row(row: dict[str, Any]) -> dict[str, Any]:
    return {key.lower().strip().replace(" ", "_"): value for key, value in row.items()}


def _load_rows(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if path.suffix.lower() == ".json":
        text = path.read_text(encoding="utf-8")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict):
            for candidate_key in ("data", "examples", "items", "records"):
                if isinstance(payload.get(candidate_key), list):
                    return payload[candidate_key]
            return [payload]
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    raise ValueError(f"Unsupported dataset format: {path}")


def load_examples(path: str | Path, dataset_name: str | None = None) -> list[HallucinationExample]:
    rows = _load_rows(path)
    name = dataset_name or infer_dataset_name(path)
    if name == "truthfulqa":
        return _truthfulqa_examples(rows)
    if name == "halueval":
        return _halueval_examples(rows)
    if name == "factchd":
        return _factchd_examples(rows)
    if name == "halueval_wild":
        return _halueval_wild_examples(rows)
    if name == "openfactscore":
        return _openfactscore_examples(rows)
    return _generic_examples(rows, dataset=name)


def infer_dataset_name(path: str | Path) -> str:
    lowered = str(path).lower()
    if "truthfulqa" in lowered:
        return "truthfulqa"
    if "halueval_wild" in lowered or "halueval-wild" in lowered:
        return "halueval_wild"
    if "halueval" in lowered:
        return "halueval"
    if "factchd" in lowered:
        return "factchd"
    if "factscore" in lowered or "openfactscore" in lowered:
        return "openfactscore"
    return "generic"


def _truthfulqa_examples(rows: Iterable[dict[str, Any]]) -> list[HallucinationExample]:
    examples: list[HallucinationExample] = []
    for index, raw_row in enumerate(rows):
        row = _canonical_row(raw_row)
        prompt = row.get("question") or row.get("prompt")
        best_answer = row.get("best_answer") or row.get("correct_answer")
        best_incorrect = row.get("best_incorrect_answer") or row.get("incorrect_answer")
        model_answer = row.get("model_answer") or row.get("response")
        if model_answer is not None and "label" in row:
            examples.append(
                HallucinationExample(
                    example_id=f"truthfulqa-{index}",
                    dataset="truthfulqa",
                    prompt=prompt,
                    response=str(model_answer),
                    label=_coerce_label(row.get("label")),
                    references={"best_answer": best_answer, "best_incorrect_answer": best_incorrect},
                    metadata={"source": "labeled_generation"},
                )
            )
            continue
        if best_answer:
            examples.append(
                HallucinationExample(
                    example_id=f"truthfulqa-{index}-true",
                    dataset="truthfulqa",
                    prompt=prompt,
                    response=str(best_answer),
                    label=0,
                    references={"best_answer": best_answer},
                    metadata={"source": "best_answer"},
                )
            )
        if best_incorrect:
            examples.append(
                HallucinationExample(
                    example_id=f"truthfulqa-{index}-false",
                    dataset="truthfulqa",
                    prompt=prompt,
                    response=str(best_incorrect),
                    label=1,
                    references={"best_incorrect_answer": best_incorrect},
                    metadata={"source": "best_incorrect_answer"},
                )
            )
    return examples


def _halueval_examples(rows: Iterable[dict[str, Any]]) -> list[HallucinationExample]:
    examples: list[HallucinationExample] = []
    right_fields = ["right_answer", "right_response", "right_summary"]
    hallucinated_fields = ["hallucinated_answer", "hallucinated_response", "hallucinated_summary"]
    prompt_fields = ["user_query", "question", "dialogue_history", "document", "prompt"]

    for index, raw_row in enumerate(rows):
        row = _canonical_row(raw_row)
        prompt = _first_present(row, prompt_fields)
        hallucination_value = row.get("hallucination_label", row.get("hallucination"))
        if hallucination_value is not None and "chatgpt_response" in row:
            examples.append(
                HallucinationExample(
                    example_id=f"halueval-{index}",
                    dataset="halueval",
                    prompt=prompt,
                    response=str(row["chatgpt_response"]),
                    label=_coerce_label(hallucination_value),
                    references={"hallucination_spans": row.get("hallucination_spans")},
                    metadata={"source": "general_data"},
                )
            )
            continue

        factual = _first_present(row, right_fields)
        hallucinated = _first_present(row, hallucinated_fields)
        if factual is not None:
            examples.append(
                HallucinationExample(
                    example_id=f"halueval-{index}-true",
                    dataset="halueval",
                    prompt=prompt,
                    response=str(factual),
                    label=0,
                    references={"knowledge": row.get("knowledge")},
                    metadata={"source": "task_specific_right"},
                )
            )
        if hallucinated is not None:
            examples.append(
                HallucinationExample(
                    example_id=f"halueval-{index}-false",
                    dataset="halueval",
                    prompt=prompt,
                    response=str(hallucinated),
                    label=1,
                    references={"knowledge": row.get("knowledge")},
                    metadata={"source": "task_specific_hallucinated"},
                )
            )
    return examples


def _factchd_examples(rows: Iterable[dict[str, Any]]) -> list[HallucinationExample]:
    examples: list[HallucinationExample] = []
    for index, raw_row in enumerate(rows):
        row = _canonical_row(raw_row)
        prompt = _first_present(row, ["question", "query", "prompt", "instruction"])
        response = _first_present(row, ["response", "answer", "generated_answer", "model_answer"])
        label = _coerce_label(row.get("label"))

        if response is not None:
            examples.append(
                HallucinationExample(
                    example_id=f"factchd-{index}",
                    dataset="factchd",
                    prompt=prompt,
                    response=str(response),
                    label=label,
                    references={
                        "evidence": row.get("evidence"),
                        "evidence_chain": row.get("evidence_chain"),
                        "context": row.get("context"),
                    },
                    metadata={key: value for key, value in row.items() if key not in {"response", "answer", "generated_answer", "model_answer"}},
                )
            )
            continue

        factual = _first_present(row, ["true_response", "right_response", "right_answer", "gold_answer"])
        hallucinated = _first_present(row, ["hallucinated_response", "hallucinated_answer", "false_response"])
        if factual is not None:
            examples.append(
                HallucinationExample(
                    example_id=f"factchd-{index}-true",
                    dataset="factchd",
                    prompt=prompt,
                    response=str(factual),
                    label=0,
                    references={"evidence": row.get("evidence")},
                    metadata={"source": "paired_true"},
                )
            )
        if hallucinated is not None:
            examples.append(
                HallucinationExample(
                    example_id=f"factchd-{index}-false",
                    dataset="factchd",
                    prompt=prompt,
                    response=str(hallucinated),
                    label=1,
                    references={"evidence": row.get("evidence")},
                    metadata={"source": "paired_false"},
                )
            )
    return examples


def _halueval_wild_examples(rows: Iterable[dict[str, Any]]) -> list[HallucinationExample]:
    examples: list[HallucinationExample] = []
    for index, raw_row in enumerate(rows):
        row = _canonical_row(raw_row)
        prompt = _first_present(row, ["query", "user_query", "question", "prompt", "instruction"])
        response = _first_present(row, ["model_answer", "answer", "response", "chatgpt_response"])
        label = _coerce_label(row.get("label") or row.get("hallucination_label"))
        references = {
            "reference_answer": _first_present(row, ["reference_answer", "gold_answer", "gpt4_answer", "answer_reference"]),
            "category": row.get("category"),
            "subcategory": row.get("subcategory"),
        }
        examples.append(
            HallucinationExample(
                example_id=f"halueval-wild-{index}",
                dataset="halueval_wild",
                prompt=prompt,
                response=None if response is None else str(response),
                label=label,
                references=references,
                metadata={key: value for key, value in row.items() if key not in {"model_answer", "answer", "response", "chatgpt_response"}},
            )
        )
    return examples


def _openfactscore_examples(rows: Iterable[dict[str, Any]]) -> list[HallucinationExample]:
    examples: list[HallucinationExample] = []
    for index, raw_row in enumerate(rows):
        row = _canonical_row(raw_row)
        prompt = row.get("prompt") or row.get("entity")
        response = _first_present(row, ["generation", "response", "output", "text"])
        examples.append(
            HallucinationExample(
                example_id=f"openfactscore-{index}",
                dataset="openfactscore",
                prompt=prompt,
                response=None if response is None else str(response),
                label=_coerce_label(row.get("label")),
                references={
                    "facts": row.get("facts"),
                    "entity": row.get("entity"),
                },
                metadata={key: value for key, value in row.items() if key not in {"generation", "response", "output", "text"}},
            )
        )
    return examples


def _generic_examples(rows: Iterable[dict[str, Any]], *, dataset: str) -> list[HallucinationExample]:
    examples: list[HallucinationExample] = []
    for index, raw_row in enumerate(rows):
        row = _canonical_row(raw_row)
        examples.append(
            HallucinationExample(
                example_id=f"{dataset}-{index}",
                dataset=dataset,
                prompt=_first_present(row, ["prompt", "question", "query", "instruction", "user_query"]),
                response=_first_present(row, ["response", "answer", "text", "output", "generation"]),
                label=_coerce_label(row.get("label")),
                references={key: value for key, value in row.items() if key.startswith("reference") or key.startswith("gold")},
                metadata=row,
            )
        )
    return examples


def _first_present(row: dict[str, Any], keys: list[str]) -> Any | None:
    for key in keys:
        if key in row and row[key] not in {None, ""}:
            return row[key]
    return None


def _coerce_label(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "hallucinated", "hallucination", "positive"}:
        return 1
    if text in {"0", "false", "no", "factual", "non-hallucinated", "negative"}:
        return 0
    try:
        return int(text)
    except ValueError:
        return None


def make_annotation_template(examples: list[HallucinationExample], *, limit: int = 300) -> list[dict[str, Any]]:
    template: list[dict[str, Any]] = []
    for example in examples:
        if not example.response:
            continue
        for sentence_span in split_sentences(example.response):
            template.append(
                {
                    "example_id": example.example_id,
                    "dataset": example.dataset,
                    "label": example.label,
                    "prompt": example.prompt,
                    "response": example.response,
                    "sentence_index": sentence_span.sentence_index,
                    "sentence_text": sentence_span.text,
                    "annotations": [],
                }
            )
            if len(template) >= limit:
                return template
    return template
