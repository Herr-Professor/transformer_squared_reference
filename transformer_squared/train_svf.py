"""Minimal REINFORCE training script for a math SVF expert."""

from __future__ import annotations

import argparse
import random
import re
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

from .model import DEFAULT_MODEL_NAME, TransformerSquaredModel

MATH_SYSTEM_PROMPT = """You are a helpful math assistant.

Solve the user's problem carefully. Put the final answer inside \\boxed{}.
"""

BOXED_PATTERN = re.compile(r"\\boxed\{([^}]*)\}")
NUMBER_PATTERN = re.compile(r"-?(?:\d+\.\d+|\d+/\d+|\d+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--output-path", default="checkpoints/math_expert.pt")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--kl-coeff", type=float, default=0.01)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--subset-size", type=int, default=256)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_messages(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": MATH_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def extract_gsm8k_target(answer: str) -> str:
    match = re.search(r"####\s*([^\n]+)", answer)
    if match is None:
        raise ValueError(f"Could not parse GSM8K target from answer: {answer!r}")
    return normalize_answer(match.group(1))


def extract_prediction(text: str) -> str:
    boxed = BOXED_PATTERN.findall(text)
    if boxed:
        return normalize_answer(boxed[-1])

    numbers = NUMBER_PATTERN.findall(text.replace(",", ""))
    if numbers:
        return normalize_answer(numbers[-1])

    return normalize_answer(text)


def normalize_answer(text: str) -> str:
    normalized = text.strip()
    normalized = normalized.replace(",", "")
    normalized = normalized.replace("$", "")
    normalized = normalized.replace(" ", "")
    if normalized.endswith("."):
        normalized = normalized[:-1]
    normalized = normalized.lower()

    try:
        if "/" in normalized and normalized.count("/") == 1:
            fraction_value = Fraction(normalized)
            if fraction_value.denominator == 1:
                return str(fraction_value.numerator)
            return str(float(fraction_value))

        numeric_value = float(normalized)
        if numeric_value.is_integer():
            return str(int(numeric_value))
        return str(numeric_value).rstrip("0").rstrip(".")
    except ValueError:
        pass

    return normalized.lower()


def sample_completion(
    wrapper: TransformerSquaredModel,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> tuple[str, torch.Tensor, torch.Tensor, int]:
    prompt = wrapper.render_chat(messages)
    inputs = wrapper.tokenizer(prompt, return_tensors="pt")
    inputs = {name: tensor.to(wrapper.device) for name, tensor in inputs.items()}

    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": wrapper.tokenizer.pad_token_id,
        "eos_token_id": wrapper.tokenizer.eos_token_id,
        "use_cache": True,
        "do_sample": temperature > 0,
    }
    if temperature > 0:
        generation_kwargs["temperature"] = temperature
        generation_kwargs["top_p"] = top_p

    with torch.no_grad():
        output_ids = wrapper.model.generate(**inputs, **generation_kwargs)

    prompt_length = inputs["input_ids"].shape[-1]
    generated_ids = output_ids[:, prompt_length:]
    completion = wrapper.tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()
    return completion, output_ids, generated_ids, prompt_length


def compute_policy_gradient_loss(
    wrapper: TransformerSquaredModel,
    full_ids: torch.Tensor,
    generated_ids: torch.Tensor,
    prompt_length: int,
    reward: float,
    kl_coeff: float,
) -> tuple[torch.Tensor, float]:
    wrapper.clear_cached_weights()
    if wrapper.device.type == "mps":
        torch.mps.empty_cache()

    if generated_ids.shape[-1] == 0:
        zero = torch.zeros((), device=wrapper.device, requires_grad=True)
        return zero, 0.0

    outputs = wrapper.model(full_ids)
    logits = outputs.logits[:, prompt_length - 1 : -1, :]
    current_log_probs = F.log_softmax(logits, dim=-1)
    selected_log_probs = current_log_probs.gather(2, generated_ids.unsqueeze(-1)).squeeze(-1)
    log_likelihood = selected_log_probs.sum(dim=-1)

    with torch.no_grad():
        with wrapper.use_expert(None):
            wrapper.clear_cached_weights()
            if wrapper.device.type == "mps":
                torch.mps.empty_cache()
            base_outputs = wrapper.model(full_ids)
            base_logits = base_outputs.logits[:, prompt_length - 1 : -1, :]
            base_log_probs = F.log_softmax(base_logits, dim=-1)

    wrapper.clear_cached_weights()
    if wrapper.device.type == "mps":
        torch.mps.empty_cache()

    kl_div = F.kl_div(
        current_log_probs,
        base_log_probs,
        log_target=True,
        reduction="batchmean",
    )
    loss = (-reward * log_likelihood).mean() + kl_coeff * kl_div
    return loss, float(kl_div.item())


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    wrapper = TransformerSquaredModel(
        model_name=args.model_name,
        device=args.device,
    )
    wrapper.model.eval()

    optimizer = torch.optim.Adam(wrapper.trainable_parameters, lr=args.lr)
    dataset = load_dataset("gsm8k", "main", split="train")
    if args.subset_size > 0:
        subset_size = min(args.subset_size, len(dataset))
        dataset = dataset.shuffle(seed=args.seed).select(range(subset_size))

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    reward_window: list[float] = []
    start_time = time.time()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        batch_loss = torch.zeros((), device=wrapper.device)
        batch_rewards: list[float] = []
        batch_kls: list[float] = []

        for _ in range(args.batch_size):
            sample_index = random.randrange(len(dataset))
            sample = dataset[sample_index]
            target = extract_gsm8k_target(sample["answer"])
            messages = build_messages(sample["question"])

            completion, output_ids, generated_ids, prompt_length = sample_completion(
                wrapper=wrapper,
                messages=messages,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
            )
            prediction = extract_prediction(completion)
            reward = 1.0 if prediction == target else -1.0

            loss, kl_value = compute_policy_gradient_loss(
                wrapper=wrapper,
                full_ids=output_ids,
                generated_ids=generated_ids,
                prompt_length=prompt_length,
                reward=reward,
                kl_coeff=args.kl_coeff,
            )
            batch_loss = batch_loss + (loss / args.batch_size)
            batch_rewards.append(reward)
            batch_kls.append(kl_value)

        batch_loss.backward()
        torch.nn.utils.clip_grad_norm_(wrapper.trainable_parameters, max_norm=1.0)
        optimizer.step()
        wrapper.model.eval()

        reward_window.extend(batch_rewards)
        reward_window = reward_window[-50:]

        if step % args.log_every == 0 or step == 1:
            elapsed = time.time() - start_time
            avg_reward = sum(batch_rewards) / len(batch_rewards)
            avg_kl = sum(batch_kls) / len(batch_kls)
            running_reward = sum(reward_window) / len(reward_window)
            print(
                f"step={step} "
                f"loss={batch_loss.item():.4f} "
                f"reward={avg_reward:.3f} "
                f"running_reward={running_reward:.3f} "
                f"kl={avg_kl:.4f} "
                f"elapsed_s={elapsed:.1f}"
            )

        if step % args.save_every == 0 or step == args.steps:
            checkpoint_path = output_path.with_name(f"{output_path.stem}_step{step}{output_path.suffix}")
            wrapper.save_expert(checkpoint_path)
            wrapper.save_expert(output_path)

    print(f"Saved final expert to {output_path}")


if __name__ == "__main__":
    main()
