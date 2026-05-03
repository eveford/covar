from __future__ import annotations

import re
from collections import defaultdict

from covar.types import GenerationTrace, SentenceSpan, TokenRisk
from covar.utils import span_overlap

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for", "from", "has", "have",
    "he", "her", "hers", "him", "his", "i", "in", "is", "it", "its", "me", "my", "of", "on", "or",
    "our", "ours", "she", "that", "the", "their", "theirs", "them", "they", "this", "those", "to",
    "was", "we", "were", "what", "when", "where", "which", "who", "why", "with", "you", "your",
    "yours",
}

FACT_POS = {"PROPN", "NOUN", "VERB", "NUM", "ADJ"}
COMMON_VERBS = {
    "am", "are", "be", "became", "become", "build", "built", "created", "create", "discover",
    "discovered", "founded", "founded", "has", "have", "invent", "invented", "is", "lead", "led",
    "located", "published", "release", "released", "serve", "served", "was", "were",
}

WORD_PATTERN = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*|\d+(?:\.\d+)?")


def split_sentences(text: str) -> list[SentenceSpan]:
    spans: list[SentenceSpan] = []
    start = 0
    sentence_index = 0
    length = len(text)

    def flush(end: int) -> None:
        nonlocal start, sentence_index
        chunk = text[start:end]
        trimmed_left = len(chunk) - len(chunk.lstrip())
        trimmed_right = len(chunk.rstrip())
        if trimmed_right <= trimmed_left:
            start = end
            return
        char_start = start + trimmed_left
        char_end = start + trimmed_right
        spans.append(
            SentenceSpan(
                sentence_index=sentence_index,
                text=text[char_start:char_end],
                char_start=char_start,
                char_end=char_end,
            )
        )
        sentence_index += 1
        start = end

    for index, char in enumerate(text):
        is_terminal = char in ".!?"
        if char == "\n":
            flush(index + 1)
            continue
        if not is_terminal:
            continue
        next_char = text[index + 1] if index + 1 < length else ""
        if index + 1 == length or next_char.isspace():
            flush(index + 1)

    if start < length:
        flush(length)
    return spans


def _heuristic_pos(token_text: str) -> str:
    lowered = token_text.lower()
    if lowered in STOPWORDS:
        return "STOP"
    if re.fullmatch(r"\d+(?:\.\d+)?", token_text):
        return "NUM"
    if token_text[:1].isupper():
        return "PROPN"
    if lowered in COMMON_VERBS or lowered.endswith(("ed", "ing", "ize", "ise")):
        return "VERB"
    if lowered.endswith(("ous", "ful", "ive", "al", "ic", "ish", "less", "able", "ible", "ary")):
        return "ADJ"
    return "NOUN"


def _heuristic_fact_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for match in WORD_PATTERN.finditer(text):
        start, end = match.span()
        token_text = match.group(0)
        pos = _heuristic_pos(token_text)
        if pos in FACT_POS and (token_text.lower() not in STOPWORDS or pos in {"PROPN", "NUM"}):
            spans.append((start, end, pos))
    return spans


def build_fact_token_mask(
    text: str,
    token_offsets: list[tuple[int, int]],
    token_texts: list[str],
) -> tuple[list[SentenceSpan], list[bool], list[int]]:
    sentence_spans = split_sentences(text)
    fact_spans = _heuristic_fact_spans(text)
    mask: list[bool] = []
    token_to_sentence: list[int] = []

    for offset, token_text in zip(token_offsets, token_texts, strict=True):
        sentence_index = -1
        for sentence_span in sentence_spans:
            if span_overlap(offset, (sentence_span.char_start, sentence_span.char_end)) > 0:
                sentence_index = sentence_span.sentence_index
                break
        if sentence_index == -1 and sentence_spans:
            for sentence_span in reversed(sentence_spans):
                if offset[0] >= sentence_span.char_start:
                    sentence_index = sentence_span.sentence_index
                    break
            if sentence_index == -1:
                sentence_index = sentence_spans[0].sentence_index
        token_to_sentence.append(sentence_index)

        stripped = token_text.strip()
        if not stripped or not any(ch.isalnum() for ch in stripped):
            mask.append(False)
            continue
        if stripped.lower() in STOPWORDS:
            mask.append(False)
            continue

        is_fact = any(span_overlap(offset, (fact_start, fact_end)) > 0 for fact_start, fact_end, _ in fact_spans)
        mask.append(is_fact)
    return sentence_spans, mask, token_to_sentence


def annotate_trace(trace: GenerationTrace) -> tuple[list[SentenceSpan], list[TokenRisk]]:
    sentence_spans, fact_mask, token_to_sentence = build_fact_token_mask(
        trace.generated_text,
        trace.token_offsets,
        trace.token_texts,
    )

    token_risks: list[TokenRisk] = []
    for step, is_fact, sentence_index in zip(trace.steps, fact_mask, token_to_sentence, strict=True):
        token_risks.append(
            TokenRisk(
                step_index=step.step_index,
                sentence_index=sentence_index,
                token_id=step.chosen_token_id,
                token_text=step.chosen_token_text,
                token_offset=step.chosen_token_offset,
                is_fact_bearing=is_fact,
                mc=step.mc,
                chosen_prob=step.chosen_prob,
                entropy=step.entropy,
                margin=step.margin,
                vanilla_rcv=step.vanilla_rcv,
                semantic_rcv=step.semantic_rcv,
                mean_semantic_weight=step.mean_semantic_weight,
                contradiction_mass=step.contradiction_mass,
                argmax_token_id=step.argmax_token_id,
                argmax_token_text=step.argmax_token_text,
                topk_tokens=list(step.topk_tokens),
                topk_probs=list(step.topk_probs),
            )
        )
    return sentence_spans, token_risks


def group_token_indices_by_sentence(token_risks: list[TokenRisk]) -> dict[int, list[int]]:
    grouped: dict[int, list[int]] = defaultdict(list)
    for index, token_risk in enumerate(token_risks):
        grouped[token_risk.sentence_index].append(index)
    return dict(grouped)
