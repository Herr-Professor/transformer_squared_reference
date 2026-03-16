"""HuggingFace model wrapper with SVF-patched linear layers."""

from __future__ import annotations

import contextlib
import os
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterator, Mapping, MutableMapping, Optional, Union

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from .svf import SVFLinear

DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-Math-1.5B-Instruct"
ExpertState = Mapping[str, torch.Tensor]
ExpertInput = Union[str, Path, ExpertState]

# Xet-backed transfers occasionally fail on large model downloads on macOS with resumable-range
# errors. Defaulting this off keeps the reference implementation usable out of the box.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def resolve_default_device(explicit_device: Optional[str] = None) -> torch.device:
    """Prefer MPS on Apple Silicon and fall back to CPU."""

    if explicit_device is not None:
        return torch.device(explicit_device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_default_dtype(device: torch.device) -> torch.dtype:
    """Use MPS-safe defaults."""

    if device.type == "mps":
        return torch.float16
    return torch.float32


class TransformerSquaredModel:
    """Wrap a causal language model and replace its linear layers with SVF layers."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: Optional[str] = None,
        torch_dtype: Optional[torch.dtype] = None,
        trust_remote_code: bool = False,
        patch_linears: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = resolve_default_device(device)
        self.torch_dtype = torch_dtype or resolve_default_dtype(self.device)

        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
        )
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=self.torch_dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=trust_remote_code,
        )
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        self.svf_layers: "OrderedDict[str, SVFLinear]" = OrderedDict()
        if patch_linears:
            self.patch_linear_layers()

        self.model.to(self.device)
        self.model.eval()

    def patch_linear_layers(self) -> int:
        """Replace every ``nn.Linear`` module in the model with ``SVFLinear``."""

        num_patched = 0
        self.svf_layers.clear()

        for module_name, module in list(self.model.named_modules()):
            for child_name, child in list(module.named_children()):
                if not isinstance(child, nn.Linear):
                    continue

                full_name = f"{module_name}.{child_name}" if module_name else child_name
                svf_layer = SVFLinear(child)
                setattr(module, child_name, svf_layer)
                self.svf_layers[full_name] = svf_layer
                num_patched += 1

        return num_patched

    @property
    def trainable_parameters(self) -> list[nn.Parameter]:
        return [layer.z for layer in self.svf_layers.values()]

    def get_expert_state(self, cpu: bool = True) -> Dict[str, torch.Tensor]:
        """Collect the current ``z`` vectors keyed by layer name."""

        state: Dict[str, torch.Tensor] = {}
        for name, layer in self.svf_layers.items():
            vector = layer.export_expert_vector()
            if cpu:
                vector = vector.cpu()
            state[name] = vector
        return state

    def save_expert(self, path: Union[str, Path]) -> Path:
        """Save the current expert vectors to disk."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.get_expert_state(cpu=True), destination)
        return destination

    def _normalize_expert_state(
        self,
        expert: MutableMapping[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        normalized: Dict[str, torch.Tensor] = {}
        for key, value in expert.items():
            normalized_key = key
            if normalized_key.endswith(".z"):
                normalized_key = normalized_key[:-2]
            if normalized_key.startswith("svf_layers."):
                normalized_key = normalized_key[len("svf_layers.") :]
            normalized[normalized_key] = value
        return normalized

    def load_expert(self, expert: ExpertInput, strict: bool = True) -> None:
        """Load a set of expert vectors into the patched SVF layers."""

        if isinstance(expert, (str, Path)):
            payload = torch.load(Path(expert), map_location="cpu")
            if not isinstance(payload, Mapping):
                raise TypeError("Saved expert must be a mapping of layer names to tensors.")
            expert_state = self._normalize_expert_state(dict(payload))
        else:
            expert_state = self._normalize_expert_state(dict(expert))

        missing = []
        for name, layer in self.svf_layers.items():
            vector = expert_state.get(name)
            if vector is None:
                missing.append(name)
                continue
            layer.set_expert_vector(vector)

        if strict and missing:
            missing_preview = ", ".join(missing[:5])
            raise KeyError(f"Expert is missing {len(missing)} SVF vectors. First missing entries: {missing_preview}")

    def reset_expert(self) -> None:
        """Set all SVF vectors back to ones."""

        for layer in self.svf_layers.values():
            layer.reset_expert()

    def clear_cached_weights(self) -> None:
        """Release inference-time reconstructed weights."""

        for layer in self.svf_layers.values():
            layer.clear_cached_weight()

    @contextlib.contextmanager
    def use_expert(self, expert: Optional[ExpertInput]) -> Iterator[None]:
        """Temporarily swap experts in or out of the model."""

        previous_state = self.get_expert_state(cpu=False)
        try:
            if expert is None:
                self.reset_expert()
            else:
                self.load_expert(expert, strict=True)
            yield
        finally:
            self.load_expert(previous_state, strict=True)

    def render_chat(
        self,
        messages: list[dict[str, str]],
        add_generation_prompt: bool = True,
    ) -> str:
        """Render a chat prompt using the tokenizer's template when available."""

        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )

        rendered_messages = []
        for message in messages:
            rendered_messages.append(f"{message['role'].upper()}: {message['content']}")
        if add_generation_prompt:
            rendered_messages.append("ASSISTANT:")
        return "\n\n".join(rendered_messages)

    def generate_text(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> tuple[str, str]:
        """Generate text from a list of chat messages."""

        prompt = self.render_chat(messages)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {name: tensor.to(self.device) for name, tensor in inputs.items()}

        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if temperature > 0:
            generation_kwargs.update(
                {
                    "do_sample": True,
                    "temperature": temperature,
                    "top_p": top_p,
                }
            )
        else:
            generation_kwargs["do_sample"] = False

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **generation_kwargs)

        prompt_length = inputs["input_ids"].shape[-1]
        generated_ids = output_ids[0, prompt_length:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return text.strip(), prompt
