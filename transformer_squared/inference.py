"""Two-pass prompt-based inference for Transformer^2."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .model import ExpertInput, TransformerSquaredModel

DEFAULT_CLASSIFICATION_PROMPT = """Analyze the given question and classify it into one of two categories: 'math' or 'others'.

1. Math: Questions involving calculations, equations, formulas, proofs, arithmetic, algebra, geometry, or numerical reasoning.
2. Others: Any prompt that is not primarily a math problem.

Instructions:
- Do not solve the question.
- Do not explain your choice.
- Choose the dominant category.
- Return the final classification inside \\boxed{} notation.
- Output exactly one line.

Format your response exactly like this:
Classification: \\boxed{math}
"""

DEFAULT_ANSWER_SYSTEM_PROMPT = """You are a careful and concise assistant.

If the user is asking a math question, solve it clearly and put the final answer inside \\boxed{}.
If the question is not mathematical, answer normally.
"""

BOXED_PATTERN = re.compile(r"\\boxed\{([^}]*)\}")


def extract_boxed_text(text: str) -> Optional[str]:
    """Extract the first token inside ``\\boxed{...}``."""

    match = BOXED_PATTERN.search(text)
    if match is None:
        return None
    return match.group(1).strip()


def parse_dispatch_label(text: str) -> str:
    """Parse the classification response into ``math`` or ``others``."""

    boxed = extract_boxed_text(text)
    candidate = boxed if boxed is not None else text
    candidate = candidate.strip().lower()

    if "math" in candidate:
        return "math"
    if "others" in candidate or "other" in candidate:
        return "others"
    return "others"


def build_classification_messages(
    user_prompt: str,
    system_prompt: str = DEFAULT_CLASSIFICATION_PROMPT,
) -> list[dict[str, str]]:
    """Build pass-1 messages for prompt-based dispatch."""

    classification_request = (
        f"{system_prompt}\n\n"
        f"Question:\n{user_prompt}\n\n"
        "Remember: do not solve the question. Respond with exactly one classification line.\n"
        "Classification:"
    )
    return [
        {"role": "user", "content": classification_request},
    ]


@dataclass
class TwoPassResult:
    """Structured output of the two-pass pipeline."""

    classification: str
    classification_raw: str
    expert_applied: bool
    response: str


class TwoPassInferenceEngine:
    """Run prompt-based dispatch followed by adapted generation."""

    def __init__(
        self,
        model_wrapper: TransformerSquaredModel,
        math_expert: Optional[ExpertInput] = None,
    ) -> None:
        self.model_wrapper = model_wrapper
        self.math_expert = math_expert

    def classify(
        self,
        user_prompt: str,
        system_prompt: str = DEFAULT_CLASSIFICATION_PROMPT,
        max_new_tokens: int = 32,
    ) -> tuple[str, str]:
        """Pass 1: ask the base model whether the prompt is math or others."""

        messages = build_classification_messages(user_prompt=user_prompt, system_prompt=system_prompt)
        with self.model_wrapper.use_expert(None):
            raw_text, _ = self.model_wrapper.generate_text(
                messages,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
            )
        return parse_dispatch_label(raw_text), raw_text

    def run(
        self,
        user_prompt: str,
        answer_system_prompt: str = DEFAULT_ANSWER_SYSTEM_PROMPT,
        classification_system_prompt: str = DEFAULT_CLASSIFICATION_PROMPT,
        classification_max_new_tokens: int = 32,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> TwoPassResult:
        """Run the full two-pass inference pipeline."""

        classification, raw_text = self.classify(
            user_prompt=user_prompt,
            system_prompt=classification_system_prompt,
            max_new_tokens=classification_max_new_tokens,
        )

        expert_to_use = self.math_expert if classification == "math" and self.math_expert is not None else None
        messages = [
            {"role": "system", "content": answer_system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        with self.model_wrapper.use_expert(expert_to_use):
            response, _ = self.model_wrapper.generate_text(
                messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )

        return TwoPassResult(
            classification=classification,
            classification_raw=raw_text,
            expert_applied=expert_to_use is not None,
            response=response,
        )
