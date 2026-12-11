"""TSST v2: bounded spectral routing memory with task-residual routing.

This module is additive: it reuses SAME experts/statistics without modifying the
published SAME or TSST-v1 implementations.  The only trainable router tensor is
the existing ``lora_router.weight``; in v2 it represents the current task's
residual and is consolidated into a fixed-capacity memory at task boundaries.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from PEFT.tuners.custom import same as same_impl


@dataclass
class TSSTV2Config(same_impl.SAMEConfig):
    tsst_v2_memory_capacity: int = field(default=4)
    tsst_v2_retrieval_top_k: int = field(default=2)
    tsst_v2_key_rank: int = field(default=8)
    tsst_v2_key_temperature: float = field(default=0.20)
    tsst_v2_gate_max: float = field(default=0.35)
    tsst_v2_prior_strength: float = field(default=0.25)
    tsst_v2_residual_scale: float = field(default=1.0)
    tsst_v2_memory_decay: float = field(default=0.90)
    tsst_v2_key_merge_threshold: float = field(default=0.90)
    tsst_v2_value_merge_threshold: float = field(default=0.85)
    tsst_v2_gate_sample_size: int = field(default=128)

    def __post_init__(self):
        super().__post_init__()
        # Reuse SAME's persistence type so the repository's existing PEFT
        # serializer can save/load the adapter.  The integration mapping below
        # still constructs TSSTV2Model, while the v2 manifest enforces version
        # isolation across tasks.
        self.peft_type = same_impl.PeftType.MOE_LORA_SAME


_V2_KWARG_DEFAULTS = {
    "tsst_v2_memory_capacity": 4,
    "tsst_v2_retrieval_top_k": 2,
    "tsst_v2_key_rank": 8,
    "tsst_v2_key_temperature": 0.20,
    "tsst_v2_gate_max": 0.35,
    "tsst_v2_prior_strength": 0.25,
    "tsst_v2_residual_scale": 1.0,
    "tsst_v2_memory_decay": 0.90,
    "tsst_v2_key_merge_threshold": 0.90,
    "tsst_v2_value_merge_threshold": 0.85,
    "tsst_v2_gate_sample_size": 128,
}


def _pop_v2_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {name: kwargs.pop(name, default) for name, default in _V2_KWARG_DEFAULTS.items()}


class _TSSTV2RoutingMixin:
    """Shared v2 behavior for dense and bitsandbytes SAME linear layers."""

    def _init_tsst_v2_state(self, adapter_name: str, config: dict[str, Any]) -> None:
        self.tsst_v2_memory_capacity = int(config["tsst_v2_memory_capacity"])
        self.tsst_v2_retrieval_top_k = int(config["tsst_v2_retrieval_top_k"])
        self.tsst_v2_key_rank = min(
            int(config["tsst_v2_key_rank"]), int(self.max_components), int(self.in_features)
        )
        self.tsst_v2_key_temperature = float(config["tsst_v2_key_temperature"])
        self.tsst_v2_gate_max = float(config["tsst_v2_gate_max"])
        self.tsst_v2_prior_strength = float(config["tsst_v2_prior_strength"])
        self.tsst_v2_residual_scale = float(config["tsst_v2_residual_scale"])
        self.tsst_v2_memory_decay = float(config["tsst_v2_memory_decay"])
        self.tsst_v2_key_merge_threshold = float(config["tsst_v2_key_merge_threshold"])
        self.tsst_v2_value_merge_threshold = float(config["tsst_v2_value_merge_threshold"])
        self.tsst_v2_gate_sample_size = int(config["tsst_v2_gate_sample_size"])
        self._validate_tsst_v2_config()

        router = self.lora_router[adapter_name].weight
        device, dtype = router.device, router.dtype
        capacity = self.tsst_v2_memory_capacity
        rank = self.tsst_v2_key_rank

        self.register_buffer(
            f"tsst_v2_memory_U_{adapter_name}",
            torch.zeros(capacity, self.in_features, rank, device=device, dtype=dtype),
        )
        self.register_buffer(
            f"tsst_v2_memory_S_{adapter_name}",
            torch.zeros(capacity, rank, device=device, dtype=dtype),
        )
        self.register_buffer(
            f"tsst_v2_memory_mean_{adapter_name}",
            torch.zeros(capacity, self.in_features, device=device, dtype=dtype),
        )
        self.register_buffer(
            f"tsst_v2_memory_router_{adapter_name}",
            torch.zeros(capacity, self.expert_num, self.in_features, device=device, dtype=dtype),
        )
        self.register_buffer(
            f"tsst_v2_memory_prior_{adapter_name}",
            torch.full(
                (capacity, self.expert_num),
                1.0 / max(1, self.expert_num),
                device=device,
                dtype=dtype,
            ),
        )
        self.register_buffer(
            f"tsst_v2_memory_valid_{adapter_name}",
            torch.zeros(capacity, device=device, dtype=torch.bool),
        )
        self.register_buffer(
            f"tsst_v2_memory_usage_{adapter_name}",
            torch.zeros(capacity, device=device, dtype=torch.float32),
        )
        self.register_buffer(
            f"tsst_v2_memory_task_id_{adapter_name}",
            torch.full((capacity,), -1, device=device, dtype=torch.int64),
        )
        self.register_buffer(
            f"tsst_v2_task_feature_sum_{adapter_name}",
            torch.zeros(self.in_features, device=device, dtype=torch.float32),
        )
        self.register_buffer(
            f"tsst_v2_task_feature_count_{adapter_name}",
            torch.zeros((), device=device, dtype=torch.int64),
        )
        self.register_buffer(
            f"tsst_v2_task_retrieval_sum_{adapter_name}",
            torch.zeros(capacity, device=device, dtype=torch.float32),
        )
        self.register_buffer(
            f"tsst_v2_task_residual_coeff_sum_{adapter_name}",
            torch.zeros((), device=device, dtype=torch.float32),
        )
        self.register_buffer(
            f"tsst_v2_task_retrieval_count_{adapter_name}",
            torch.zeros((), device=device, dtype=torch.int64),
        )
        self.register_buffer(
            f"tsst_v2_last_consolidated_task_{adapter_name}",
            torch.full((), -1, device=device, dtype=torch.int64),
        )
        self.register_buffer(
            f"tsst_v2_state_version_{adapter_name}",
            torch.tensor(2, device=device, dtype=torch.int64),
        )

        # Parent initialization must keep v1 buffers disabled.  Enabling this
        # flag afterwards routes the shared SAME forward through our override.
        self.tsst_arch_enabled = True
        self._same_diag.update(
            {
                "tsst_v2_retrieval_count": 0,
                "tsst_v2_retrieval_confidence_sum": 0.0,
                "tsst_v2_residual_coeff_sum": 0.0,
                "tsst_v2_slot_top1_counts": [0 for _ in range(capacity)],
            }
        )

    def _validate_tsst_v2_config(self) -> None:
        if self.tsst_v2_memory_capacity < 1:
            raise ValueError("tsst_v2_memory_capacity must be at least 1")
        if not 1 <= self.tsst_v2_retrieval_top_k <= self.tsst_v2_memory_capacity:
            raise ValueError("tsst_v2_retrieval_top_k must be in [1, memory_capacity]")
        if self.tsst_v2_key_rank < 1:
            raise ValueError("tsst_v2_key_rank must be at least 1")
        if self.tsst_v2_key_temperature <= 0:
            raise ValueError("tsst_v2_key_temperature must be positive")
        if not 0 <= self.tsst_v2_gate_max <= 1:
            raise ValueError("tsst_v2_gate_max must be in [0, 1]")
        if self.tsst_v2_prior_strength < 0 or self.tsst_v2_residual_scale < 0:
            raise ValueError("v2 prior/residual scales must be non-negative")
        if not 0 <= self.tsst_v2_memory_decay < 1:
            raise ValueError("tsst_v2_memory_decay must be in [0, 1)")
        if not 0 <= self.tsst_v2_key_merge_threshold <= 1:
            raise ValueError("tsst_v2_key_merge_threshold must be in [0, 1]")
        if not -1 <= self.tsst_v2_value_merge_threshold <= 1:
            raise ValueError("tsst_v2_value_merge_threshold must be in [-1, 1]")
        if self.tsst_v2_gate_sample_size < 1:
            raise ValueError("tsst_v2_gate_sample_size must be at least 1")

    def _tsst_v2_sample_rows(self, x_flat: torch.Tensor) -> torch.Tensor:
        if x_flat.shape[0] <= self.tsst_v2_gate_sample_size:
            return x_flat
        indices = torch.linspace(
            0,
            x_flat.shape[0] - 1,
            steps=self.tsst_v2_gate_sample_size,
            device=x_flat.device,
        ).long()
        return x_flat.index_select(0, indices)

    @torch.no_grad()
    def _update_tsst_v2_task_features(self, x_flat: torch.Tensor, adapter: str) -> None:
        if not self.training or same_impl._same_inside_activation_checkpoint_recompute():
            return
        sample = self._tsst_v2_sample_rows(x_flat.detach()).float()
        feature_sum = getattr(self, f"tsst_v2_task_feature_sum_{adapter}")
        feature_count = getattr(self, f"tsst_v2_task_feature_count_{adapter}")
        feature_sum.add_(sample.sum(dim=0).to(device=feature_sum.device, dtype=feature_sum.dtype))
        feature_count.add_(int(sample.shape[0]))

    @torch.no_grad()
    def _tsst_v2_retrieval(
        self, sample: torch.Tensor, adapter: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        valid = getattr(self, f"tsst_v2_memory_valid_{adapter}")
        valid_indices = torch.nonzero(valid, as_tuple=False).flatten()
        if valid_indices.numel() == 0:
            return None

        memory_u = getattr(self, f"tsst_v2_memory_U_{adapter}").float()
        memory_s = getattr(self, f"tsst_v2_memory_S_{adapter}").float()
        memory_mean = getattr(self, f"tsst_v2_memory_mean_{adapter}").float()
        compute = sample.detach().float()
        current_mean = compute.mean(dim=0)
        scores = []
        for raw_index in valid_indices:
            index = int(raw_index.item())
            singular = memory_s[index]
            rank = int((singular > 1e-8).sum().item())
            if rank == 0:
                scores.append(compute.new_zeros(()))
                continue
            centered = compute - memory_mean[index].unsqueeze(0)
            total = centered.square().sum(dim=-1).clamp_min(1e-8)
            projected = (centered @ memory_u[index, :, :rank]).square().sum(dim=-1)
            subspace_affinity = (projected / total).mean().clamp(0.0, 1.0)
            mean_cosine = F.cosine_similarity(
                current_mean.unsqueeze(0), memory_mean[index].unsqueeze(0), dim=-1, eps=1e-8
            ).squeeze(0)
            mean_affinity = ((mean_cosine + 1.0) * 0.5).clamp(0.0, 1.0)
            scores.append(0.85 * subspace_affinity + 0.15 * mean_affinity)
        score_tensor = torch.stack(scores)
        top_k = min(self.tsst_v2_retrieval_top_k, int(valid_indices.numel()))
        top_scores, top_local = torch.topk(score_tensor, k=top_k, largest=True)
        top_indices = valid_indices.index_select(0, top_local)
        top_weights = F.softmax(top_scores / self.tsst_v2_key_temperature, dim=0)
        confidence = (top_weights * top_scores).sum().clamp(0.0, 1.0)

        slot_weights = torch.zeros(
            self.tsst_v2_memory_capacity, device=compute.device, dtype=torch.float32
        )
        slot_weights.scatter_(0, top_indices.to(slot_weights.device), top_weights.to(slot_weights))
        coefficients = confidence * slot_weights

        memory_router = getattr(self, f"tsst_v2_memory_router_{adapter}").float()
        memory_prior = getattr(self, f"tsst_v2_memory_prior_{adapter}").float()
        base_weight = torch.einsum("c,ced->ed", coefficients, memory_router)
        prior = torch.einsum("c,ce->e", slot_weights, memory_prior)
        prior = prior.clamp_min(1e-8)
        prior = prior / prior.sum().clamp_min(1e-8)
        return base_weight, prior, confidence, slot_weights

    def _tsst_mix_routing(
        self,
        fast_routing: torch.Tensor,
        x_flat: torch.Tensor,
        adapter: str,
        *,
        base_temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._update_tsst_v2_task_features(x_flat, adapter)
        sample = self._tsst_v2_sample_rows(x_flat)
        retrieved = self._tsst_v2_retrieval(sample, adapter)
        if retrieved is None:
            return fast_routing, fast_routing.new_zeros(())

        base_weight, prior, confidence, slot_weights = retrieved
        gate = (self.tsst_v2_gate_max * confidence).clamp(0.0, self.tsst_v2_gate_max)
        residual_coeff = (1.0 - gate).clamp(0.0, 1.0)
        residual_weight = self.lora_router[adapter].weight
        compute = sample.to(dtype=residual_weight.dtype)
        temperature = max(1e-6, float(base_temperature))
        base_logits = F.linear(
            compute, base_weight.to(device=compute.device, dtype=compute.dtype)
        )
        residual_logits = F.linear(compute, residual_weight)
        logits = (
            base_logits + self.tsst_v2_residual_scale * residual_coeff * residual_logits
        ) / temperature
        if self.tsst_v2_prior_strength > 0:
            logits = logits + (
                confidence
                * self.tsst_v2_prior_strength
                * prior.to(device=logits.device, dtype=logits.dtype).log().unsqueeze(0)
            )
        routing = F.softmax(logits, dim=-1).mean(dim=0).to(dtype=fast_routing.dtype)
        routing = routing / routing.sum().clamp_min(1e-8)

        if self.training and not same_impl._same_inside_activation_checkpoint_recompute():
            with torch.no_grad():
                retrieval_sum = getattr(self, f"tsst_v2_task_retrieval_sum_{adapter}")
                retrieval_sum.add_(
                    (confidence * slot_weights).to(
                        device=retrieval_sum.device, dtype=retrieval_sum.dtype
                    )
                )
                residual_sum = getattr(
                    self, f"tsst_v2_task_residual_coeff_sum_{adapter}"
                )
                residual_sum.add_(residual_coeff.to(residual_sum))
                getattr(self, f"tsst_v2_task_retrieval_count_{adapter}").add_(1)
                usage = getattr(self, f"tsst_v2_memory_usage_{adapter}")
                usage.mul_(0.995).add_(0.005 * slot_weights.to(usage))

        if not same_impl._same_inside_activation_checkpoint_recompute():
            stats = getattr(self, "_same_diag", {})
            stats["tsst_v2_retrieval_count"] = int(
                stats.get("tsst_v2_retrieval_count", 0)
            ) + 1
            stats["tsst_v2_retrieval_confidence_sum"] = float(
                stats.get("tsst_v2_retrieval_confidence_sum", 0.0)
            ) + float(confidence.item())
            stats["tsst_v2_residual_coeff_sum"] = float(
                stats.get("tsst_v2_residual_coeff_sum", 0.0)
            ) + float(residual_coeff.item())
            counts = stats.get("tsst_v2_slot_top1_counts")
            if isinstance(counts, list) and len(counts) == self.tsst_v2_memory_capacity:
                counts[int(torch.argmax(slot_weights).item())] += 1
        return routing, gate.to(device=fast_routing.device, dtype=fast_routing.dtype)

    @staticmethod
    def _tsst_v2_cosine(left: torch.Tensor, right: torch.Tensor) -> float:
        return float(
            F.cosine_similarity(
                left.float().reshape(1, -1), right.float().reshape(1, -1), dim=-1, eps=1e-8
            ).item()
        )

    @torch.no_grad()
    def _tsst_v2_key_similarity(
        self,
        left_u: torch.Tensor,
        left_s: torch.Tensor,
        left_mean: torch.Tensor,
        right_u: torch.Tensor,
        right_s: torch.Tensor,
        right_mean: torch.Tensor,
    ) -> float:
        left_rank = int((left_s.float() > 1e-8).sum().item())
        right_rank = int((right_s.float() > 1e-8).sum().item())
        rank = min(left_rank, right_rank)
        if rank == 0:
            return 0.0
        overlap = left_u[:, :rank].float().T @ right_u[:, :rank].float()
        subspace = float((overlap.square().sum() / max(1, rank)).clamp(0.0, 1.0).item())
        mean = (self._tsst_v2_cosine(left_mean, right_mean) + 1.0) * 0.5
        return max(0.0, min(1.0, 0.85 * subspace + 0.15 * mean))

    @torch.no_grad()
    def _tsst_v2_effective_router(self, adapter: str) -> torch.Tensor:
        residual = self.lora_router[adapter].weight.detach().float()
        valid = getattr(self, f"tsst_v2_memory_valid_{adapter}")
        retrieval_count = int(
            getattr(self, f"tsst_v2_task_retrieval_count_{adapter}").item()
        )
        if not bool(valid.any().item()):
            return residual
        if retrieval_count <= 0:
            raise RuntimeError("TSST v2 cannot consolidate: no retrieval observations")
        retrieval_sum = getattr(self, f"tsst_v2_task_retrieval_sum_{adapter}").float()
        coefficients = retrieval_sum / float(retrieval_count)
        memory_router = getattr(self, f"tsst_v2_memory_router_{adapter}").float()
        base = torch.einsum("c,ced->ed", coefficients, memory_router)
        residual_coeff = float(
            getattr(self, f"tsst_v2_task_residual_coeff_sum_{adapter}").item()
        ) / float(retrieval_count)
        return base + self.tsst_v2_residual_scale * residual_coeff * residual

    @torch.no_grad()
    def _tsst_v2_choose_replacement(self, adapter: str) -> int:
        valid = getattr(self, f"tsst_v2_memory_valid_{adapter}")
        invalid = torch.nonzero(~valid, as_tuple=False).flatten()
        if invalid.numel() > 0:
            return int(invalid[0].item())
        usage = getattr(self, f"tsst_v2_memory_usage_{adapter}").float()
        usage_norm = usage / usage.max().clamp_min(1e-8)
        memory_u = getattr(self, f"tsst_v2_memory_U_{adapter}")
        memory_s = getattr(self, f"tsst_v2_memory_S_{adapter}")
        memory_mean = getattr(self, f"tsst_v2_memory_mean_{adapter}")
        novelty = torch.ones_like(usage_norm)
        for i in range(self.tsst_v2_memory_capacity):
            similarities = []
            for j in range(self.tsst_v2_memory_capacity):
                if i == j:
                    continue
                similarities.append(
                    self._tsst_v2_key_similarity(
                        memory_u[i], memory_s[i], memory_mean[i],
                        memory_u[j], memory_s[j], memory_mean[j],
                    )
                )
            novelty[i] = 1.0 - max(similarities, default=0.0)
        utility = 0.5 * usage_norm + 0.5 * novelty
        return int(torch.argmin(utility).item())

    @torch.no_grad()
    def _tsst_v2_merge_basis(
        self,
        old_u: torch.Tensor,
        old_s: torch.Tensor,
        new_u: torch.Tensor,
        new_s: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        decay = self.tsst_v2_memory_decay
        weighted_old = math.sqrt(decay) * old_u.float() * old_s.float().unsqueeze(0)
        weighted_new = math.sqrt(1.0 - decay) * new_u.float() * new_s.float().unsqueeze(0)
        merged = torch.cat([weighted_old, weighted_new], dim=1)
        u, s, _ = torch.linalg.svd(merged, full_matrices=False)
        rank = self.tsst_v2_key_rank
        return u[:, :rank], s[:rank]

    @torch.no_grad()
    def consolidate_tsst_v2_state(self, adapter: str, task_id: int) -> bool:
        last_task = int(getattr(self, f"tsst_v2_last_consolidated_task_{adapter}").item())
        if last_task == int(task_id):
            return False
        feature_count = int(getattr(self, f"tsst_v2_task_feature_count_{adapter}").item())
        if feature_count <= 0:
            raise RuntimeError("TSST v2 cannot consolidate: no task features were observed")

        current_router = self._tsst_v2_effective_router(adapter)
        feature_mean = (
            getattr(self, f"tsst_v2_task_feature_sum_{adapter}").float()
            / float(feature_count)
        )
        current_u_full = getattr(self, f"cov_U_{adapter}").detach().float()
        current_s_full = getattr(self, f"cov_S_{adapter}").detach().float()
        rank = self.tsst_v2_key_rank
        current_u = current_u_full[:, :rank]
        current_s = current_s_full[:rank]
        if int((current_s > 1e-8).sum().item()) == 0:
            raise RuntimeError("TSST v2 cannot consolidate: current spectral key is empty")
        current_prior = getattr(self, f"importance_{adapter}").detach().float().clamp_min(0.0)
        current_prior = current_prior / current_prior.sum().clamp_min(1e-8)

        memory_u = getattr(self, f"tsst_v2_memory_U_{adapter}")
        memory_s = getattr(self, f"tsst_v2_memory_S_{adapter}")
        memory_mean = getattr(self, f"tsst_v2_memory_mean_{adapter}")
        memory_router = getattr(self, f"tsst_v2_memory_router_{adapter}")
        memory_prior = getattr(self, f"tsst_v2_memory_prior_{adapter}")
        memory_valid = getattr(self, f"tsst_v2_memory_valid_{adapter}")
        memory_usage = getattr(self, f"tsst_v2_memory_usage_{adapter}")
        memory_task_id = getattr(self, f"tsst_v2_memory_task_id_{adapter}")

        merge_index = None
        best_key = -1.0
        for raw_index in torch.nonzero(memory_valid, as_tuple=False).flatten():
            index = int(raw_index.item())
            key_similarity = self._tsst_v2_key_similarity(
                current_u, current_s, feature_mean,
                memory_u[index], memory_s[index], memory_mean[index],
            )
            value_similarity = self._tsst_v2_cosine(current_router, memory_router[index])
            if (
                key_similarity >= self.tsst_v2_key_merge_threshold
                and value_similarity >= self.tsst_v2_value_merge_threshold
                and key_similarity > best_key
            ):
                merge_index = index
                best_key = key_similarity

        if merge_index is None:
            index = self._tsst_v2_choose_replacement(adapter)
            memory_u[index].copy_(current_u.to(memory_u))
            memory_s[index].copy_(current_s.to(memory_s))
            memory_mean[index].copy_(feature_mean.to(memory_mean))
            memory_router[index].copy_(current_router.to(memory_router))
            memory_prior[index].copy_(current_prior.to(memory_prior))
            memory_usage[index] = 1.0
        else:
            index = merge_index
            merged_u, merged_s = self._tsst_v2_merge_basis(
                memory_u[index], memory_s[index], current_u, current_s
            )
            decay = self.tsst_v2_memory_decay
            memory_u[index].copy_(merged_u.to(memory_u))
            memory_s[index].copy_(merged_s.to(memory_s))
            memory_mean[index].mul_(decay).add_((1.0 - decay) * feature_mean.to(memory_mean))
            memory_router[index].mul_(decay).add_((1.0 - decay) * current_router.to(memory_router))
            memory_prior[index].mul_(decay).add_((1.0 - decay) * current_prior.to(memory_prior))
            memory_prior[index].div_(memory_prior[index].sum().clamp_min(1e-8))
            memory_usage[index] = memory_usage[index] + 1.0

        memory_valid[index] = True
        memory_task_id[index] = int(task_id)
        self.lora_router[adapter].weight.zero_()
        getattr(self, f"tsst_v2_task_feature_sum_{adapter}").zero_()
        getattr(self, f"tsst_v2_task_feature_count_{adapter}").zero_()
        getattr(self, f"tsst_v2_task_retrieval_sum_{adapter}").zero_()
        getattr(self, f"tsst_v2_task_residual_coeff_sum_{adapter}").zero_()
        getattr(self, f"tsst_v2_task_retrieval_count_{adapter}").zero_()
        getattr(self, f"tsst_v2_last_consolidated_task_{adapter}").fill_(int(task_id))
        return True


class TSSTV2Linear(_TSSTV2RoutingMixin, same_impl.SAMELinear):
    def __init__(self, *args, **kwargs):
        v2_config = _pop_v2_kwargs(kwargs)
        kwargs["tsst_arch_enabled"] = False
        super().__init__(*args, **kwargs)
        adapter_name = args[0] if args else kwargs.get("adapter_name")
        self._init_tsst_v2_state(adapter_name, v2_config)


if same_impl.is_bnb_available():

    class TSSTV2Linear8bitLt(_TSSTV2RoutingMixin, same_impl.SAMELinear8bitLt):
        def __init__(self, *args, **kwargs):
            v2_config = _pop_v2_kwargs(kwargs)
            kwargs["tsst_arch_enabled"] = False
            super().__init__(*args, **kwargs)
            adapter_name = args[0] if args else kwargs.get("adapter_name")
            self._init_tsst_v2_state(adapter_name, v2_config)


class TSSTV2Model(same_impl.SAMEModel):
    """SAME tuner model that creates v2 router layers for linear targets."""

    def _create_new_module(self, lora_config, adapter_name, target, training, layer):
        bias = hasattr(target, "bias") and target.bias is not None
        kwargs = {
            "r": lora_config.r,
            "lora_alpha": lora_config.lora_alpha,
            "lora_dropout": lora_config.lora_dropout,
            "fan_in_fan_out": lora_config.fan_in_fan_out,
            "init_lora_weights": lora_config.init_lora_weights,
            "task_embedding_dim": lora_config.task_embedding_dim,
            "expert_num": lora_config.expert_num,
            "cur_task": lora_config.cur_task,
            "layer_id": layer,
            "tau_score": lora_config.tau_score,
            "curvature_mu": lora_config.curvature_mu,
            "window_size": lora_config.window_size,
            "max_components": lora_config.max_components,
            "cumulative_energy_ratio": lora_config.cumulative_energy_ratio,
            "tsst_arch_enabled": False,
        }
        for name in _V2_KWARG_DEFAULTS:
            kwargs[name] = getattr(lora_config, name)

        loaded_in_4bit = getattr(self.model, "is_loaded_in_4bit", False)
        loaded_in_8bit = getattr(self.model, "is_loaded_in_8bit", False)
        if loaded_in_4bit:
            raise RuntimeError("TSST v2 currently supports dense or 8-bit linear layers, not 4-bit")

        if (
            loaded_in_8bit
            and same_impl.is_bnb_available()
            and isinstance(target, same_impl.bnb.nn.Linear8bitLt)
        ):
            eightbit_kwargs = kwargs.copy()
            eightbit_kwargs.update(
                {
                    "has_fp16_weights": target.state.has_fp16_weights,
                    "memory_efficient_backward": getattr(
                        target.state, "memory_efficient_backward", False
                    ),
                    "threshold": target.state.threshold,
                    "index": target.index,
                }
            )
            return TSSTV2Linear8bitLt(
                adapter_name,
                target.in_features,
                target.out_features,
                bias=bias,
                train_signal=training,
                **eightbit_kwargs,
            )

        if isinstance(target, torch.nn.Linear):
            in_features, out_features = target.in_features, target.out_features
            if kwargs["fan_in_fan_out"]:
                warnings.warn("fan_in_fan_out=True for Linear; forcing False")
                kwargs["fan_in_fan_out"] = lora_config.fan_in_fan_out = False
        elif isinstance(target, same_impl.Conv1D):
            in_features, out_features = (
                target.weight.ds_shape if hasattr(target.weight, "ds_shape") else target.weight.shape
            )
            kwargs["is_target_conv_1d_layer"] = True
            if not kwargs["fan_in_fan_out"]:
                warnings.warn("fan_in_fan_out=False for Conv1D; forcing True")
                kwargs["fan_in_fan_out"] = lora_config.fan_in_fan_out = True
        else:
            raise ValueError(f"TSST v2 target module {target} is not a supported linear layer")

        return TSSTV2Linear(
            adapter_name,
            in_features,
            out_features,
            bias=bias,
            train_signal=training,
            **kwargs,
        )


__all__ = [
    "TSSTV2Config",
    "TSSTV2Model",
    "TSSTV2Linear",
    "TSSTV2Linear8bitLt" if same_impl.is_bnb_available() else "TSSTV2Linear",
]
