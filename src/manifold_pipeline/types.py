from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class PromptSample:
    sample_id: str
    source_split: str
    dataset_name: str
    prompt: str
    choices: Optional[list[str]]
    answer_index: Optional[int]
    metadata: dict


@dataclass
class ProbeRecord:
    sample_id: str
    source_split: str
    dataset_name: str
    prediction_text: str
    prediction_index: Optional[int]
    prediction_parse_success: int
    prediction_from_generation: int
    prompt_prediction_text: str
    prompt_prediction_index: Optional[int]
    answer_index: Optional[int]
    is_correct: Optional[int]
    confidence: float
    entropy: float
    prompt_tokens: int
    prompt_logit_margin: float = 0.0
    prompt_b_minus_a_margin: float = 0.0
    generated_tokens_target: int = 0
    generated_tokens_actual: int = 0
    generated_text: str = ""
    generated_token_logprob_mean: float = float("nan")
    generated_token_logprob_sum: float = float("nan")
