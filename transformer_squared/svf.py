"""Singular Value Fine-tuning (SVF) layers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class SVFDecomposition:
    """Container for the SVD factors of a linear layer."""

    u: torch.Tensor
    s: torch.Tensor
    vt: torch.Tensor


def decompose_linear_weight(linear: nn.Linear) -> SVFDecomposition:
    """Compute a compact SVD for a linear layer in float32 on CPU."""

    weight = linear.weight.detach().to(dtype=torch.float32, device="cpu")
    u, s, vt = torch.linalg.svd(weight, full_matrices=False)
    return SVFDecomposition(u=u, s=s, vt=vt)


class SVFLinear(nn.Module):
    """Wrap an ``nn.Linear`` with a learnable singular-value scaling vector.

    Given a weight matrix ``W = U Σ Vᵀ``, SVF keeps ``U``, ``Σ`` and ``Vᵀ`` frozen and learns
    only a vector ``z``. At inference and training time the effective weight becomes:

    ``W' = U (Σ ⊗ diag(z)) Vᵀ``.

    Because ``Σ`` is diagonal, the implementation scales the singular values directly rather than
    materializing an explicit diagonal matrix.
    """

    def __init__(self, linear: nn.Linear):
        super().__init__()
        decomposition = decompose_linear_weight(linear)

        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.rank = decomposition.s.numel()

        self.register_buffer("u", decomposition.u)
        self.register_buffer("s", decomposition.s)
        self.register_buffer("vt", decomposition.vt)

        if linear.bias is None:
            self.register_buffer("bias", None)
        else:
            self.register_buffer("bias", linear.bias.detach().clone())

        self.z = nn.Parameter(torch.ones_like(self.s))
        self._cached_weight: Optional[torch.Tensor] = None
        self._cached_weight_meta: Optional[tuple[str, str, int]] = None

    def _invalidate_cache(self) -> None:
        self._cached_weight = None
        self._cached_weight_meta = None

    def clear_cached_weight(self) -> None:
        """Drop any inference-time cached reconstruction."""

        self._invalidate_cache()

    @property
    def weight(self) -> torch.Tensor:
        """Expose the effective weight for interoperability with HF modules."""

        return self.effective_weight()

    def effective_weight(
        self,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Reconstruct the adapted weight matrix ``W'``."""

        target_device = device if device is not None else self.z.device
        target_dtype = dtype if dtype is not None else self.z.dtype
        cache_meta = (str(target_device), str(target_dtype), int(self.z._version))
        can_use_cache = not self.training and not torch.is_grad_enabled()

        if can_use_cache and self._cached_weight is not None and self._cached_weight_meta == cache_meta:
            return self._cached_weight

        u = self.u.to(device=target_device, dtype=target_dtype)
        s = self.s.to(device=target_device, dtype=target_dtype)
        vt = self.vt.to(device=target_device, dtype=target_dtype)
        z = self.z.to(device=target_device, dtype=target_dtype)

        scaled_s = s * z
        weight = (u * scaled_s.unsqueeze(0)) @ vt

        if can_use_cache:
            self._cached_weight = weight
            self._cached_weight_meta = cache_meta

        return weight

    def set_expert_vector(self, z: torch.Tensor) -> None:
        """Load an external expert vector into the layer."""

        if z.shape != self.z.shape:
            raise ValueError(f"Expected z with shape {tuple(self.z.shape)}, got {tuple(z.shape)}")
        with torch.no_grad():
            self.z.copy_(z.to(device=self.z.device, dtype=self.z.dtype))
        self._invalidate_cache()

    def reset_expert(self) -> None:
        """Restore identity behavior by setting ``z`` to all ones."""

        with torch.no_grad():
            self.z.fill_(1.0)
        self._invalidate_cache()

    def export_expert_vector(self) -> torch.Tensor:
        """Return a detached copy of the current expert vector."""

        return self.z.detach().clone()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.effective_weight(dtype=x.dtype, device=x.device)
        bias = None if self.bias is None else self.bias.to(device=x.device, dtype=x.dtype)
        return F.linear(x, weight, bias)

    def extra_repr(self) -> str:
        has_bias = self.bias is not None
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, bias={has_bias}"
        )
