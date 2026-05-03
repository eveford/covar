from __future__ import annotations

import json
import random
from dataclasses import field
from pathlib import Path
from typing import Any, Iterable

from covar.dataclass_compat import dataclass
from covar.types import GenerationStepTrace, GenerationTrace, LayerDistributionTrace


def _require_torch() -> Any:
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "PyTorch is required for model tracing and generation. Install a platform-appropriate torch wheel first."
        ) from exc
    return torch


@dataclass(slots=True)
class SamplingConfig:
    max_new_tokens: int = 64
    temperature: float = 0.0
    top_p: float = 1.0
    do_sample: bool = False
    seed: int | None = None
    top_k_trace: int = 10
    collect_layer_indices: tuple[int, ...] = ()
    stop_token_ids: tuple[int, ...] = ()
    semantic_embedding_source: str = "output"
    normalize_semantic_embeddings: bool = True
    trace_special_stop_tokens: bool = False

    def __post_init__(self) -> None:
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive.")
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative.")
        if not 0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1].")
        if self.top_k_trace <= 1:
            raise ValueError("top_k_trace must be >= 2.")
        if self.semantic_embedding_source not in {"output", "input"}:
            raise ValueError("semantic_embedding_source must be 'output' or 'input'.")


class HFGenerationRunner:
    def __init__(self, model: Any, tokenizer: Any, *, model_name: str | None = None) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name or getattr(model, "name_or_path", model.__class__.__name__)

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        *,
        tokenizer_name: str | None = None,
        device_map: str | dict[str, Any] | None = "auto",
        torch_dtype: str | None = "auto",
        trust_remote_code: bool = True,
        **model_kwargs: Any,
    ) -> "HFGenerationRunner":
        torch = _require_torch()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = getattr(torch, torch_dtype) if isinstance(torch_dtype, str) and torch_dtype not in {"auto", ""} else torch_dtype
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name or model_name, trust_remote_code=trust_remote_code)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map=device_map,
            torch_dtype=dtype,
            trust_remote_code=trust_remote_code,
            **model_kwargs,
        )
        model.eval()
        return cls(model, tokenizer, model_name=model_name)

    def generate(self, prompt: str, config: SamplingConfig) -> GenerationTrace:
        torch = _require_torch()
        self._seed_everything(config.seed)
        tokenized = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
        input_ids = tokenized["input_ids"].to(self._model_device())
        attention_mask = tokenized.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self._model_device())

        embedding_matrix = self._embedding_matrix(config.semantic_embedding_source)
        generated_text = ""
        steps: list[GenerationStepTrace] = []
        stop_token_ids = set(config.stop_token_ids)
        eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_token_id is not None:
            stop_token_ids.add(int(eos_token_id))

        with torch.inference_mode():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
                output_hidden_states=bool(config.collect_layer_indices),
                return_dict=True,
            )
            past_key_values = outputs.past_key_values
            next_logits = outputs.logits[:, -1, :][0]
            hidden_states = outputs.hidden_states

            for step_index in range(config.max_new_tokens):
                layer_traces = self._extract_layer_traces(
                    hidden_states,
                    config.collect_layer_indices,
                    config.top_k_trace,
                )
                step = self._build_generation_step(
                    next_logits,
                    generated_text,
                    step_index=step_index,
                    embedding_matrix=embedding_matrix,
                    top_k=config.top_k_trace,
                    temperature=config.temperature,
                    do_sample=config.do_sample,
                    top_p=config.top_p,
                    normalize_semantic_embeddings=config.normalize_semantic_embeddings,
                    layer_traces=layer_traces,
                    stop_token_ids=stop_token_ids,
                    trace_special_stop_tokens=config.trace_special_stop_tokens,
                )
                steps.append(step)
                generated_text += step.chosen_token_text

                if step.chosen_token_id in stop_token_ids:
                    break

                next_input_ids = torch.tensor([[step.chosen_token_id]], device=self._model_device())
                outputs = self.model(
                    input_ids=next_input_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                    output_hidden_states=bool(config.collect_layer_indices),
                    return_dict=True,
                )
                past_key_values = outputs.past_key_values
                next_logits = outputs.logits[:, -1, :][0]
                hidden_states = outputs.hidden_states

        return GenerationTrace(
            model_name=self.model_name,
            prompt=prompt,
            generated_text=generated_text,
            prompt_token_ids=[int(token_id) for token_id in input_ids[0].tolist()],
            steps=steps,
            metadata={
                "mode": "generate",
                "sampling_config": {
                    "max_new_tokens": config.max_new_tokens,
                    "temperature": config.temperature,
                    "top_p": config.top_p,
                    "do_sample": config.do_sample,
                    "seed": config.seed,
                    "top_k_trace": config.top_k_trace,
                    "semantic_embedding_source": config.semantic_embedding_source,
                    "normalize_semantic_embeddings": config.normalize_semantic_embeddings,
                    "collect_layer_indices": list(config.collect_layer_indices),
                },
            },
        )

    def trace_response(
        self,
        prompt: str,
        response: str,
        *,
        top_k: int = 10,
        collect_layer_indices: Iterable[int] = (),
        semantic_embedding_source: str = "output",
        normalize_semantic_embeddings: bool = True,
    ) -> GenerationTrace:
        torch = _require_torch()
        full_encoding, prompt_length, metadata = self._encode_prompt_response(prompt, response)
        full_ids = full_encoding["input_ids"].to(self._model_device())
        attention_mask = full_encoding.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self._model_device())
        response_length = full_ids.shape[-1] - prompt_length
        if response_length <= 0:
            return GenerationTrace(
                model_name=self.model_name,
                prompt=prompt,
                generated_text="",
                prompt_token_ids=[int(token_id) for token_id in full_ids[0].tolist()],
                steps=[],
                metadata={"mode": "trace_response", **metadata},
            )

        embedding_matrix = self._embedding_matrix(semantic_embedding_source)
        generated_text = ""
        steps: list[GenerationStepTrace] = []
        layer_indices = tuple(sorted(set(int(index) for index in collect_layer_indices)))

        with torch.inference_mode():
            model_inputs = {
                "input_ids": full_ids[:, :-1],
                "return_dict": True,
            }
            if attention_mask is not None:
                model_inputs["attention_mask"] = attention_mask[:, :-1]
            if layer_indices:
                model_inputs["output_hidden_states"] = True
            outputs = self.model(**model_inputs)
            target_ids = full_ids[:, 1:]
            start_position = prompt_length - 1

            for step_index in range(response_length):
                position = start_position + step_index
                step_logits = outputs.logits[0, position, :]
                chosen_token_id = int(target_ids[0, position].item())
                layer_traces = self._extract_layer_traces_from_sequence(
                    outputs.hidden_states,
                    position,
                    layer_indices,
                    top_k,
                )
                step = self._build_teacher_forced_step(
                    step_logits,
                    chosen_token_id=chosen_token_id,
                    generated_text=generated_text,
                    step_index=step_index,
                    embedding_matrix=embedding_matrix,
                    top_k=top_k,
                    normalize_semantic_embeddings=normalize_semantic_embeddings,
                    layer_traces=layer_traces,
                )
                steps.append(step)
                generated_text += step.chosen_token_text

        return GenerationTrace(
            model_name=self.model_name,
            prompt=prompt,
            generated_text=generated_text,
            prompt_token_ids=[int(token_id) for token_id in full_ids[0, :prompt_length].tolist()],
            steps=steps,
            metadata={
                "mode": "trace_response",
                "semantic_embedding_source": semantic_embedding_source,
                "normalize_semantic_embeddings": normalize_semantic_embeddings,
                "collect_layer_indices": list(layer_indices),
                **metadata,
            },
        )

    def dump_trace(self, trace: GenerationTrace, output_path: str | Path) -> None:
        path = Path(output_path)
        path.write_text(json.dumps(trace.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    def sample_texts(self, prompt: str, *, num_samples: int, config: SamplingConfig) -> list[str]:
        texts: list[str] = []
        for sample_index in range(num_samples):
            sample_seed = None if config.seed is None else config.seed + sample_index
            sample_config = SamplingConfig(
                max_new_tokens=config.max_new_tokens,
                temperature=config.temperature,
                top_p=config.top_p,
                do_sample=config.do_sample,
                seed=sample_seed,
                top_k_trace=config.top_k_trace,
                collect_layer_indices=config.collect_layer_indices,
                stop_token_ids=config.stop_token_ids,
                semantic_embedding_source=config.semantic_embedding_source,
                normalize_semantic_embeddings=config.normalize_semantic_embeddings,
                trace_special_stop_tokens=config.trace_special_stop_tokens,
            )
            texts.append(self.generate(prompt, sample_config).generated_text)
        return texts

    def _model_device(self) -> Any:
        torch = _require_torch()
        return next(self.model.parameters(), torch.empty(0)).device

    def _seed_everything(self, seed: int | None) -> None:
        if seed is None:
            return
        torch = _require_torch()
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _embedding_matrix(self, source: str) -> Any:
        embedding_module = self.model.get_output_embeddings() if source == "output" else self.model.get_input_embeddings()
        weight = embedding_module.weight
        if not getattr(weight, "is_meta", False):
            return weight

        hook = getattr(embedding_module, "_hf_hook", None)
        weights_map = getattr(hook, "weights_map", None)
        if weights_map is not None:
            try:
                resolved_weight = weights_map["weight"]
            except KeyError:
                resolved_weight = None
            if resolved_weight is not None and not getattr(resolved_weight, "is_meta", False):
                return resolved_weight

        raise RuntimeError(
            f"{source} embedding weights are on the meta device and could not be materialized from the offload hook."
        )

    def _decode_token(self, token_id: int) -> str:
        return self.tokenizer.decode(
            [int(token_id)],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

    def _build_generation_step(
        self,
        logits: Any,
        generated_text: str,
        *,
        step_index: int,
        embedding_matrix: Any,
        top_k: int,
        temperature: float,
        do_sample: bool,
        top_p: float,
        normalize_semantic_embeddings: bool,
        layer_traces: dict[str, LayerDistributionTrace],
        stop_token_ids: set[int],
        trace_special_stop_tokens: bool,
    ) -> GenerationStepTrace:
        torch = _require_torch()
        step_features = self._compute_step_features_torch(
            logits,
            embedding_matrix,
            top_k=top_k,
            normalize_semantic_embeddings=normalize_semantic_embeddings,
        )
        chosen_token_id = self._select_next_token(logits, temperature=temperature, do_sample=do_sample, top_p=top_p)
        chosen_token_text = self._decode_token(chosen_token_id)
        if chosen_token_id in stop_token_ids and not trace_special_stop_tokens:
            chosen_token_text = ""
        char_start = len(generated_text)
        char_end = char_start + len(chosen_token_text)
        return GenerationStepTrace(
            step_index=step_index,
            argmax_token_id=step_features["argmax_token_id"],
            argmax_token_text=self._decode_token(step_features["argmax_token_id"]),
            chosen_token_id=chosen_token_id,
            chosen_token_text=chosen_token_text,
            chosen_token_offset=(char_start, char_end),
            mc=step_features["mc"],
            chosen_prob=float(step_features["probs_tensor"][chosen_token_id].item()),
            entropy=step_features["entropy"],
            margin=step_features["margin"],
            residual_mean=step_features["residual_mean"],
            vanilla_rcv=step_features["vanilla_rcv"],
            semantic_rcv=step_features["semantic_rcv"],
            mean_semantic_weight=step_features["mean_semantic_weight"],
            contradiction_mass=step_features["contradiction_mass"],
            topk_token_ids=step_features["topk_token_ids"],
            topk_tokens=[self._decode_token(token_id) for token_id in step_features["topk_token_ids"]],
            topk_logits=step_features["topk_logits"],
            topk_probs=step_features["topk_probs"],
            semantic_weights=step_features["semantic_weights"],
            layer_traces=layer_traces,
        )

    def _build_teacher_forced_step(
        self,
        logits: Any,
        *,
        chosen_token_id: int,
        generated_text: str,
        step_index: int,
        embedding_matrix: Any,
        top_k: int,
        normalize_semantic_embeddings: bool,
        layer_traces: dict[str, LayerDistributionTrace],
    ) -> GenerationStepTrace:
        step_features = self._compute_step_features_torch(
            logits,
            embedding_matrix,
            top_k=top_k,
            normalize_semantic_embeddings=normalize_semantic_embeddings,
        )
        chosen_token_text = self._decode_token(chosen_token_id)
        char_start = len(generated_text)
        char_end = char_start + len(chosen_token_text)
        return GenerationStepTrace(
            step_index=step_index,
            argmax_token_id=step_features["argmax_token_id"],
            argmax_token_text=self._decode_token(step_features["argmax_token_id"]),
            chosen_token_id=chosen_token_id,
            chosen_token_text=chosen_token_text,
            chosen_token_offset=(char_start, char_end),
            mc=step_features["mc"],
            chosen_prob=float(step_features["probs_tensor"][chosen_token_id].item()),
            entropy=step_features["entropy"],
            margin=step_features["margin"],
            residual_mean=step_features["residual_mean"],
            vanilla_rcv=step_features["vanilla_rcv"],
            semantic_rcv=step_features["semantic_rcv"],
            mean_semantic_weight=step_features["mean_semantic_weight"],
            contradiction_mass=step_features["contradiction_mass"],
            topk_token_ids=step_features["topk_token_ids"],
            topk_tokens=[self._decode_token(token_id) for token_id in step_features["topk_token_ids"]],
            topk_logits=step_features["topk_logits"],
            topk_probs=step_features["topk_probs"],
            semantic_weights=step_features["semantic_weights"],
            layer_traces=layer_traces,
        )

    def _compute_step_features_torch(
        self,
        logits: Any,
        embedding_matrix: Any,
        *,
        top_k: int,
        normalize_semantic_embeddings: bool,
        eps: float = 1e-12,
    ) -> dict[str, Any]:
        torch = _require_torch()
        logits = logits.float()
        probs = torch.softmax(logits, dim=-1)
        topk_logits, topk_token_ids = torch.topk(logits, k=min(top_k, logits.shape[-1]))
        topk_probs = torch.softmax(topk_logits, dim=-1)

        residual_probs = topk_probs[1:]
        if residual_probs.numel() > 0:
            residual_mean = float(residual_probs.mean().item())
            deltas = residual_probs - residual_probs.mean()
            vanilla_rcv = float((deltas**2).mean().item())
        else:
            residual_mean = 0.0
            deltas = residual_probs
            vanilla_rcv = 0.0

        weights = self._semantic_weights_torch(
            embedding_matrix,
            topk_token_ids,
            normalize_embeddings=normalize_semantic_embeddings,
            eps=eps,
        )
        if weights.numel() > 0:
            # Align with idea.md: average the weighted residual variance over
            # the truncated residual set instead of dividing by the weight sum.
            semantic_rcv = float((weights * (deltas**2)).mean().item())
            mean_semantic_weight = float(weights.mean().item())
            contradiction_mass = float((weights * residual_probs).sum().item())
            semantic_weights = [float(item) for item in weights.detach().cpu().tolist()]
        else:
            semantic_rcv = 0.0
            mean_semantic_weight = 0.0
            contradiction_mass = 0.0
            semantic_weights = []

        if topk_probs.numel() >= 2:
            margin = float((probs[topk_token_ids[0]] - probs[topk_token_ids[1]]).item())
        else:
            margin = 0.0

        entropy = float(-(probs.clamp_min(eps) * probs.clamp_min(eps).log()).sum().item())
        return {
            "argmax_token_id": int(topk_token_ids[0].item()),
            "mc": float(probs[topk_token_ids[0]].item()),
            "entropy": entropy,
            "margin": margin,
            "residual_mean": residual_mean,
            "vanilla_rcv": vanilla_rcv,
            "semantic_rcv": semantic_rcv,
            "mean_semantic_weight": mean_semantic_weight,
            "contradiction_mass": contradiction_mass,
            "topk_token_ids": [int(token_id) for token_id in topk_token_ids.detach().cpu().tolist()],
            "topk_logits": [float(item) for item in topk_logits.detach().cpu().tolist()],
            "topk_probs": [float(item) for item in topk_probs.detach().cpu().tolist()],
            "semantic_weights": semantic_weights,
            "probs_tensor": probs.detach(),
        }

    def _semantic_weights_torch(
        self,
        embedding_matrix: Any,
        topk_token_ids: Any,
        *,
        normalize_embeddings: bool,
        eps: float,
    ) -> Any:
        torch = _require_torch()
        if topk_token_ids.shape[0] <= 1:
            return torch.zeros((0,), device=topk_token_ids.device)

        embedding_device = embedding_matrix.device
        if embedding_device.type == "meta":
            raise RuntimeError("semantic embedding matrix is still on the meta device after resolution.")

        rows = embedding_matrix[topk_token_ids.to(embedding_device)].float()
        if rows.device != topk_token_ids.device:
            rows = rows.to(topk_token_ids.device)
        anchor = rows[0]
        contenders = rows[1:]
        if normalize_embeddings:
            anchor_norm = anchor.norm().clamp_min(eps)
            contender_norms = contenders.norm(dim=-1).clamp_min(eps)
            cosine = (contenders @ anchor) / (contender_norms * anchor_norm)
        else:
            anchor_norm = anchor.norm().clamp_min(eps)
            contender_norms = contenders.norm(dim=-1).clamp_min(eps)
            cosine = (contenders @ anchor) / (contender_norms * anchor_norm)
        cosine = cosine.clamp(-1.0, 1.0)
        return ((1.0 - cosine) / 2.0).clamp(0.0, 1.0)

    def _select_next_token(self, logits: Any, *, temperature: float, do_sample: bool, top_p: float) -> int:
        torch = _require_torch()
        if not do_sample or temperature == 0.0:
            return int(torch.argmax(logits).item())

        scaled_logits = logits.float() / max(temperature, 1e-8)
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True)
            sorted_probs = torch.softmax(sorted_logits, dim=-1)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            remove_mask = cumulative > top_p
            remove_mask[1:] = remove_mask[:-1].clone()
            remove_mask[0] = False
            filtered_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
            filtered_probs = torch.softmax(filtered_logits, dim=-1)
            sampled_index = torch.multinomial(filtered_probs, num_samples=1)
            return int(sorted_indices[sampled_index].item())

        probs = torch.softmax(scaled_logits, dim=-1)
        return int(torch.multinomial(probs, num_samples=1).item())

    def _extract_layer_traces(
        self,
        hidden_states: Any,
        layer_indices: Iterable[int],
        top_k: int,
    ) -> dict[str, LayerDistributionTrace]:
        if not hidden_states or not layer_indices:
            return {}
        traces: dict[str, LayerDistributionTrace] = {}
        for layer_index in sorted(set(int(index) for index in layer_indices)):
            hidden = self._hidden_state_at_layer(hidden_states, layer_index)
            if hidden is None:
                continue
            layer_logits = self._project_hidden_to_logits(hidden)
            traces[f"layer_{layer_index}"] = self._distribution_trace_from_logits(layer_logits, top_k, f"layer_{layer_index}")
        return traces

    def _extract_layer_traces_from_sequence(
        self,
        hidden_states: Any,
        position: int,
        layer_indices: Iterable[int],
        top_k: int,
    ) -> dict[str, LayerDistributionTrace]:
        if not hidden_states or not layer_indices:
            return {}
        traces: dict[str, LayerDistributionTrace] = {}
        for layer_index in sorted(set(int(index) for index in layer_indices)):
            if layer_index + 1 >= len(hidden_states):
                continue
            hidden = hidden_states[layer_index + 1][0, position, :]
            layer_logits = self._project_hidden_to_logits(hidden)
            traces[f"layer_{layer_index}"] = self._distribution_trace_from_logits(layer_logits, top_k, f"layer_{layer_index}")
        return traces

    def _distribution_trace_from_logits(self, logits: Any, top_k: int, layer_name: str) -> LayerDistributionTrace:
        torch = _require_torch()
        probs = torch.softmax(logits.float(), dim=-1)
        topk_probs, topk_token_ids = torch.topk(probs, k=min(top_k, probs.shape[-1]))
        topk_logits = logits[topk_token_ids]
        token_ids = [int(token_id) for token_id in topk_token_ids.detach().cpu().tolist()]
        return LayerDistributionTrace(
            layer=layer_name,
            topk_token_ids=token_ids,
            topk_tokens=[self._decode_token(token_id) for token_id in token_ids],
            topk_logits=[float(item) for item in topk_logits.detach().cpu().tolist()],
            topk_probs=[float(item) for item in topk_probs.detach().cpu().tolist()],
        )

    def _hidden_state_at_layer(self, hidden_states: Any, layer_index: int) -> Any | None:
        if layer_index + 1 >= len(hidden_states):
            return None
        return hidden_states[layer_index + 1][0, -1, :]

    def _project_hidden_to_logits(self, hidden: Any) -> Any:
        hidden_batch = hidden.unsqueeze(0)
        normed = self._apply_final_norm(hidden_batch)
        output_head = self.model.get_output_embeddings()
        return output_head(normed)[0]

    def _apply_final_norm(self, hidden_batch: Any) -> Any:
        candidates = [
            ("model", "norm"),
            ("model", "final_layernorm"),
            ("transformer", "ln_f"),
            ("transformer", "norm"),
            ("gpt_neox", "final_layer_norm"),
            ("backbone", "norm"),
            ("model", "decoder", "final_layer_norm"),
            ("language_model", "model", "norm"),
        ]
        module = self.model
        for path in candidates:
            current = module
            for part in path:
                if not hasattr(current, part):
                    current = None
                    break
                current = getattr(current, part)
            if current is not None and callable(current):
                return current(hidden_batch)
        return hidden_batch

    def _encode_prompt_response(self, prompt: str, response: str) -> tuple[dict[str, Any], int, dict[str, Any]]:
        prompt_encoding = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
        full_encoding = self.tokenizer(prompt + response, return_tensors="pt", add_special_tokens=True)
        prompt_ids = prompt_encoding["input_ids"][0]
        full_ids = full_encoding["input_ids"][0]
        metadata: dict[str, Any] = {"tokenization_strategy": "prefix_match"}

        if full_ids.shape[0] >= prompt_ids.shape[0] and full_ids[: prompt_ids.shape[0]].tolist() == prompt_ids.tolist():
            return full_encoding, prompt_ids.shape[0], metadata

        response_encoding = self.tokenizer(response, return_tensors="pt", add_special_tokens=False)
        metadata["tokenization_strategy"] = "fallback_separate_response"
        input_ids = _require_torch().cat([prompt_encoding["input_ids"], response_encoding["input_ids"]], dim=-1)
        attention_mask = None
        if "attention_mask" in prompt_encoding and "attention_mask" in response_encoding:
            attention_mask = _require_torch().cat(
                [prompt_encoding["attention_mask"], response_encoding["attention_mask"]],
                dim=-1,
            )
        encoded = {"input_ids": input_ids}
        if attention_mask is not None:
            encoded["attention_mask"] = attention_mask
        return encoded, prompt_encoding["input_ids"].shape[-1], metadata
