from __future__ import annotations

from dataclasses import field
from typing import Any

from covar.dataclass_compat import dataclass
from covar.utils import to_jsonable


@dataclass(slots=True)
class LayerDistributionTrace:
    layer: str
    topk_token_ids: list[int]
    topk_tokens: list[str]
    topk_logits: list[float]
    topk_probs: list[float]

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass(slots=True)
class GenerationStepTrace:
    step_index: int
    argmax_token_id: int
    argmax_token_text: str
    chosen_token_id: int
    chosen_token_text: str
    chosen_token_offset: tuple[int, int]
    mc: float
    chosen_prob: float
    entropy: float
    margin: float
    residual_mean: float
    vanilla_rcv: float
    semantic_rcv: float
    mean_semantic_weight: float
    contradiction_mass: float
    topk_token_ids: list[int]
    topk_tokens: list[str]
    topk_logits: list[float]
    topk_probs: list[float]
    semantic_weights: list[float]
    layer_traces: dict[str, LayerDistributionTrace] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass(slots=True)
class GenerationTrace:
    model_name: str
    prompt: str
    generated_text: str
    prompt_token_ids: list[int]
    steps: list[GenerationStepTrace]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def generated_token_ids(self) -> list[int]:
        return [step.chosen_token_id for step in self.steps]

    @property
    def token_offsets(self) -> list[tuple[int, int]]:
        return [step.chosen_token_offset for step in self.steps]

    @property
    def token_texts(self) -> list[str]:
        return [step.chosen_token_text for step in self.steps]

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass(slots=True)
class TokenRisk:
    step_index: int
    sentence_index: int
    token_id: int
    token_text: str
    token_offset: tuple[int, int]
    is_fact_bearing: bool
    mc: float
    chosen_prob: float
    entropy: float
    margin: float
    vanilla_rcv: float
    semantic_rcv: float
    mean_semantic_weight: float
    contradiction_mass: float
    argmax_token_id: int
    argmax_token_text: str
    topk_tokens: list[str]
    topk_probs: list[float]

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass(slots=True)
class SentenceSpan:
    sentence_index: int
    text: str
    char_start: int
    char_end: int

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass(slots=True)
class SentenceRisk:
    sentence_index: int
    text: str
    char_start: int
    char_end: int
    token_indices: list[int]
    fact_token_indices: list[int]
    mean_mc: float
    mean_entropy: float
    mean_margin: float
    mean_rcv: float
    mean_srcv: float
    cov_mc_srcv: float
    hrs: float
    component_scores: dict[str, float] = field(default_factory=dict)
    z_components: dict[str, float] = field(default_factory=dict)
    baseline_scores: dict[str, float] = field(default_factory=dict)
    label: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)
