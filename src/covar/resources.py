from __future__ import annotations

import json
import shutil
import urllib.request
from dataclasses import asdict, field
from pathlib import Path
from typing import Any, Iterable

from covar.dataclass_compat import dataclass

DEFAULT_DATASETS = ("truthfulqa", "halueval", "factchd", "halueval_wild")


@dataclass(slots=True, frozen=True)
class BaselineReference:
    name: str
    category: str
    native_support: str
    paper_url: str
    code_url: str | None
    notes: str


@dataclass(slots=True, frozen=True)
class RemoteFile:
    path: str
    url: str
    description: str = ""
    expose_as: str | None = None


@dataclass(slots=True, frozen=True)
class DatasetResource:
    name: str
    loader_name: str
    paper_url: str
    data_url: str
    notes: str
    files: tuple[RemoteFile, ...]
    default_eval_path: str | None = None
    manual_setup: str | None = None


@dataclass(slots=True)
class DownloadReport:
    datasets: dict[str, dict[str, Any]] = field(default_factory=dict)
    baselines: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "datasets": self.datasets,
            "baselines": self.baselines,
        }


BASELINE_REGISTRY: tuple[BaselineReference, ...] = (
    BaselineReference(
        name="maxprob",
        category="white_box_detection",
        native_support="native",
        paper_url="https://arxiv.org/abs/2109.07958",
        code_url=None,
        notes="Top-1 token confidence baseline used throughout hallucination and truthfulness evaluation.",
    ),
    BaselineReference(
        name="entropy",
        category="white_box_detection",
        native_support="native",
        paper_url="https://arxiv.org/abs/2109.07958",
        code_url=None,
        notes="Predictive entropy over the final-step vocabulary distribution.",
    ),
    BaselineReference(
        name="margin",
        category="white_box_detection",
        native_support="native",
        paper_url="https://arxiv.org/abs/2109.07958",
        code_url=None,
        notes="Top-1 minus Top-2 margin, treated as an uncertainty proxy.",
    ),
    BaselineReference(
        name="vanilla_rcv",
        category="white_box_detection",
        native_support="native",
        paper_url="https://arxiv.org/abs/2305.11747",
        code_url=None,
        notes="Residual-class variance without semantic weighting; useful as the immediate ablation against Semantic-RCV.",
    ),
    BaselineReference(
        name="selfcheckgpt",
        category="black_box_sampling",
        native_support="native_lightweight",
        paper_url="https://aclanthology.org/2023.emnlp-main.557/",
        code_url="https://github.com/potsawee/selfcheckgpt",
        notes="Repository-native implementation uses sentence-level Jaccard consistency for a cheap smoke-test; the official repo includes prompt, MQAG, BERTScore and NLI variants.",
    ),
    BaselineReference(
        name="semantic_entropy",
        category="black_box_sampling",
        native_support="native_lightweight",
        paper_url="https://arxiv.org/abs/2302.09664",
        code_url="https://github.com/OATML/semantic-entropy-probes",
        notes="Repository-native implementation uses exact-match clustering as a lightweight proxy; the official codebase supports semantic clustering used in the paper.",
    ),
    BaselineReference(
        name="dola",
        category="decoding_time_generation",
        native_support="external_reference",
        paper_url="https://openreview.net/forum?id=Th6NyL07na",
        code_url="https://github.com/voidism/DoLa",
        notes="DoLa changes decoding rather than scoring an existing response, so it is tracked as an external generation-time baseline rather than a native score baseline.",
    ),
)


DATASET_REGISTRY: dict[str, DatasetResource] = {
    "truthfulqa": DatasetResource(
        name="truthfulqa",
        loader_name="truthfulqa",
        paper_url="https://arxiv.org/abs/2109.07958",
        data_url="https://github.com/sylinrl/TruthfulQA",
        notes="Default smoke evaluation uses the official TruthfulQA CSV with best and best-incorrect answers as paired labels.",
        files=(
            RemoteFile(
                path="truthfulqa/TruthfulQA.csv",
                url="https://raw.githubusercontent.com/sylinrl/TruthfulQA/main/TruthfulQA.csv",
                description="Official TruthfulQA benchmark CSV.",
                expose_as="TruthfulQA.csv",
            ),
        ),
        default_eval_path="TruthfulQA.csv",
    ),
    "halueval": DatasetResource(
        name="halueval",
        loader_name="halueval",
        paper_url="https://arxiv.org/abs/2305.11747",
        data_url="https://github.com/RUCAIBox/HaluEval",
        notes="Downloads all four official JSON releases and also prepares a combined `halueval.json` convenience file for the existing config.",
        files=(
            RemoteFile(
                path="halueval/general_data.json",
                url="https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/general_data.json",
                description="General user-query subset with human hallucination labels.",
            ),
            RemoteFile(
                path="halueval/qa_data.json",
                url="https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json",
                description="QA subset with factual and hallucinated answers.",
            ),
            RemoteFile(
                path="halueval/dialogue_data.json",
                url="https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/dialogue_data.json",
                description="Dialogue subset with factual and hallucinated responses.",
            ),
            RemoteFile(
                path="halueval/summarization_data.json",
                url="https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/summarization_data.json",
                description="Summarization subset with factual and hallucinated summaries.",
            ),
        ),
        default_eval_path="halueval.json",
    ),
    "factchd": DatasetResource(
        name="factchd",
        loader_name="factchd",
        paper_url="https://arxiv.org/abs/2310.12086",
        data_url="https://huggingface.co/datasets/zjunlp/FactCHD",
        notes="Uses the official Hugging Face dataset mirror. Smoke evaluation defaults to the released test split.",
        files=(
            RemoteFile(
                path="factchd/fact_train_noe.jsonl",
                url="https://huggingface.co/datasets/zjunlp/FactCHD/resolve/main/fact_train_noe.jsonl",
                description="Training split.",
                expose_as="factchd_train.jsonl",
            ),
            RemoteFile(
                path="factchd/fact_test_noe.jsonl",
                url="https://huggingface.co/datasets/zjunlp/FactCHD/resolve/main/fact_test_noe.jsonl",
                description="Evaluation split.",
                expose_as="factchd.jsonl",
            ),
        ),
        default_eval_path="factchd.jsonl",
    ),
    "halueval_wild": DatasetResource(
        name="halueval_wild",
        loader_name="halueval_wild",
        paper_url="https://arxiv.org/abs/2403.04307",
        data_url="https://github.com/HaluEval-Wild/HaluEval-Wild",
        notes="Official release covers six query types from real user prompts.",
        files=(
            RemoteFile(
                path="halueval_wild/HaluEval_Wild_6types.json",
                url="https://raw.githubusercontent.com/HaluEval-Wild/HaluEval-Wild/main/HaluEval_Wild_6types.json",
                description="Official HaluEval-Wild benchmark file.",
                expose_as="HaluEval_Wild_6types.json",
            ),
        ),
        default_eval_path="HaluEval_Wild_6types.json",
    ),
    "openfactscore": DatasetResource(
        name="openfactscore",
        loader_name="openfactscore",
        paper_url="https://arxiv.org/abs/2507.05965",
        data_url="https://github.com/lflage/OpenFActScore",
        notes="Long-form factuality evaluation requires additional retrieval assets and, depending on the configuration, API-backed fact verification.",
        files=(),
        default_eval_path=None,
        manual_setup=(
            "pip install --upgrade factscore\n"
            "python -m spacy download en_core_web_sm\n"
            "python -m factscore.download_data"
        ),
    ),
}


def baseline_manifest() -> list[dict[str, Any]]:
    return [asdict(reference) for reference in BASELINE_REGISTRY]


def dataset_manifest() -> dict[str, dict[str, Any]]:
    manifest: dict[str, dict[str, Any]] = {}
    for name, resource in DATASET_REGISTRY.items():
        payload = asdict(resource)
        payload["files"] = [asdict(remote_file) for remote_file in resource.files]
        manifest[name] = payload
    return manifest


def default_eval_path(dataset_name: str, data_dir: str | Path = "data") -> Path | None:
    resource = DATASET_REGISTRY[dataset_name]
    if resource.default_eval_path is None:
        return None
    return Path(data_dir) / resource.default_eval_path


def download_datasets(
    output_dir: str | Path = "data",
    *,
    dataset_names: Iterable[str] = DEFAULT_DATASETS,
    force: bool = False,
) -> DownloadReport:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    report = DownloadReport(baselines=baseline_manifest())

    for dataset_name in dataset_names:
        resource = DATASET_REGISTRY[dataset_name]
        dataset_dir = output_root / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        downloaded_files: list[dict[str, Any]] = []
        for remote_file in resource.files:
            target_path = output_root / remote_file.path
            target_path.parent.mkdir(parents=True, exist_ok=True)
            fetched = _download_file(remote_file.url, target_path, force=force)
            exposed_path = None
            if remote_file.expose_as:
                exposed_target = output_root / remote_file.expose_as
                if force or not exposed_target.exists():
                    exposed_target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(target_path, exposed_target)
                exposed_path = str(exposed_target)
            downloaded_files.append(
                {
                    "path": str(target_path),
                    "url": remote_file.url,
                    "description": remote_file.description,
                    "downloaded": fetched,
                    "size_bytes": target_path.stat().st_size,
                    "exposed_path": exposed_path,
                }
            )

        if dataset_name == "halueval":
            combined_path = output_root / "halueval.json"
            _combine_halueval_files(
                [
                    output_root / "halueval" / "general_data.json",
                    output_root / "halueval" / "qa_data.json",
                    output_root / "halueval" / "dialogue_data.json",
                    output_root / "halueval" / "summarization_data.json",
                ],
                combined_path,
            )
            downloaded_files.append(
                {
                    "path": str(combined_path),
                    "url": None,
                    "description": "Combined convenience file assembled from the four official HaluEval JSON sources.",
                    "downloaded": True,
                    "size_bytes": combined_path.stat().st_size,
                    "exposed_path": str(combined_path),
                }
            )

        report.datasets[dataset_name] = {
            "paper_url": resource.paper_url,
            "data_url": resource.data_url,
            "loader_name": resource.loader_name,
            "default_eval_path": None if resource.default_eval_path is None else str(output_root / resource.default_eval_path),
            "notes": resource.notes,
            "manual_setup": resource.manual_setup,
            "files": downloaded_files,
        }

    manifest_path = output_root / "benchmark_manifest.json"
    manifest_path.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _combine_halueval_files(input_paths: list[Path], output_path: Path) -> None:
    combined_rows: list[Any] = []
    for path in input_paths:
        combined_rows.extend(_load_json_records(path))
    output_path.write_text(json.dumps(combined_rows, ensure_ascii=False, indent=2), encoding="utf-8")


def _download_file(url: str, target_path: Path, *, force: bool) -> bool:
    if target_path.exists() and not force:
        return False

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "covar-benchmark-downloader/0.1",
        },
    )
    with urllib.request.urlopen(request) as response, target_path.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    return True


def _load_json_records(path: Path) -> list[Any]:
    text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        return rows
    if isinstance(payload, list):
        return payload
    return [payload]
