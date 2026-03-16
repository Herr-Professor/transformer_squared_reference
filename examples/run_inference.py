"""Run the two-pass Transformer^2 reference pipeline end to end."""

from __future__ import annotations

from pathlib import Path

from transformer_squared.inference import TwoPassInferenceEngine
from transformer_squared.model import DEFAULT_MODEL_NAME, TransformerSquaredModel


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    expert_path = project_root / "checkpoints" / "math_expert.pt"

    model = TransformerSquaredModel(model_name=DEFAULT_MODEL_NAME)
    pipeline = TwoPassInferenceEngine(
        model_wrapper=model,
        math_expert=expert_path if expert_path.exists() else None,
    )

    question = "If a train travels 120 miles in 2 hours, what is its average speed in miles per hour?"
    result = pipeline.run(question)

    print(f"classification: {result.classification}")
    print(f"expert_applied: {result.expert_applied}")
    print("classification_raw:")
    print(result.classification_raw)
    print("response:")
    print(result.response)


if __name__ == "__main__":
    main()
