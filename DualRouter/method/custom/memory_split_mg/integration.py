"""MemorySplit-MG: modular mistake-gated continual LoRA learning.

This is an independent research method.  It keeps a trainable LoRA adapter for
the current task and frozen LoRA snapshots for completed tasks.  The method has
three independently switchable components:

* subconscious buffer: cheap activation signatures are retained without an
  extra model call;
* recurrence consolidation: a task snapshot is consolidated into a semantic
  adapter only after repeated, context-similar observations;
* contextual reconstruction: historical adapters are similarity-weighted for
  the current input instead of being summed with fixed coefficients;
* mistake and energy gates: hard batches receive a larger, bounded loss weight
  while easy batches keep a smaller non-zero gradient; low-energy inputs can
  skip historical reads.

The current training stack exposes a batch-mean loss, not per-example losses.
Consequently the mistake gate is deliberately batch-level; it must not be
reported as a per-example implementation without extending the trainer.  The
design is inspired by the three-tier, recurrence-triggered consolidation in
RecMem (Caius Dai et al., ACL 2026 Findings), but uses local activation
signatures and frozen LoRA factors rather than an external LLM/vector store.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List

import torch
import torch.distributed as dist
import torch.nn as nn

from backbone.shared.peft_llm_targets import collect_peft_target_linear_suffixes
from method.base.context import CLContext
from method.base.integration import CLIntegration
from method.factory import CLMethodFactory

_STATE_FILE = "memory_split_mg_state.pt"
_METRICS_FILE = "memory_split_mg_metrics.json"


@dataclass
class GateMetrics:
    micro_batches: int = 0
    mistake_batches: int = 0
    skipped_batches: int = 0
    loss_ema: float = 0.0
    last_loss: float = 0.0
    last_soft_weight: float = 1.0
    soft_weight_sum: float = 0.0
    soft_weight_min: float = 1.0
    soft_weight_max: float = 1.0

    @property
    def mistake_rate(self) -> float:
        return self.mistake_batches / max(1, self.micro_batches)

    @property
    def update_rate(self) -> float:
        return 1.0 - self.skipped_batches / max(1, self.micro_batches)

    @property
    def mean_soft_weight(self) -> float:
        return self.soft_weight_sum / max(1, self.micro_batches)


class MistakeGatedMemoryBank(nn.Module):
    """Frozen historical LoRA factors plus energy and utility read gates."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        capacity: int,
        scaling: float,
        *,
        memory_topk: int,
        energy_gate_enabled: bool,
        energy_ratio: float,
        energy_ema_decay: float,
        recurrence_gate_enabled: bool = True,
        recurrence_similarity: float = 0.70,
        recurrence_min_hits: int = 3,
        subconscious_capacity: int = 16,
        semantic_decay: float = 0.50,
        memory_injection_scale: float = 0.05,
        memory_inference_enabled: bool = False,
    ) -> None:
        super().__init__()
        self.capacity = int(capacity)
        self.scaling = float(scaling)
        self.memory_topk = max(1, int(memory_topk))
        self.energy_gate_enabled = bool(energy_gate_enabled)
        self.energy_ratio = float(energy_ratio)
        self.energy_ema_decay = float(energy_ema_decay)
        self.recurrence_gate_enabled = bool(recurrence_gate_enabled)
        self.recurrence_similarity = float(recurrence_similarity)
        self.recurrence_min_hits = max(1, int(recurrence_min_hits))
        self.subconscious_capacity = max(1, int(subconscious_capacity))
        self.semantic_decay = float(semantic_decay)
        self.memory_injection_scale = max(0.0, float(memory_injection_scale))
        self.memory_inference_enabled = bool(memory_inference_enabled)
        self.memory_A = nn.ModuleList(
            [nn.Linear(in_features, rank, bias=False) for _ in range(self.capacity)]
        )
        self.memory_B = nn.ModuleList(
            [nn.Linear(rank, out_features, bias=False) for _ in range(self.capacity)]
        )
        self.register_buffer("valid_slots", torch.zeros(self.capacity, dtype=torch.bool))
        self.register_buffer("slot_utility", torch.zeros(self.capacity, dtype=torch.float32))
        self.register_buffer("slot_keys", torch.zeros(self.capacity, in_features, dtype=torch.float32))
        self.register_buffer("slot_recurrence", torch.zeros(self.capacity, dtype=torch.float32))
        self.register_buffer("subconscious_keys", torch.zeros(self.subconscious_capacity, in_features, dtype=torch.float32))
        self.register_buffer("subconscious_valid", torch.zeros(self.subconscious_capacity, dtype=torch.bool))
        self.register_buffer("subconscious_cursor", torch.tensor(0, dtype=torch.long))
        self.register_buffer("current_key_ema", torch.zeros(in_features, dtype=torch.float32))
        self.register_buffer("current_key_observations", torch.tensor(0, dtype=torch.long))
        self.register_buffer("current_recurrence_hits", torch.tensor(0, dtype=torch.long))
        self.semantic_A = nn.Linear(in_features, rank, bias=False)
        self.semantic_B = nn.Linear(rank, out_features, bias=False)
        self.register_buffer("semantic_valid", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("semantic_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("semantic_utility", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("energy_ema", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("energy_observations", torch.tensor(0, dtype=torch.long))
        self.register_buffer("memory_reads", torch.tensor(0, dtype=torch.long))
        self.register_buffer("memory_skips", torch.tensor(0, dtype=torch.long))
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        nn.init.zeros_(self.semantic_A.weight)
        nn.init.zeros_(self.semantic_B.weight)

    @torch.no_grad()
    def store(
        self,
        slot: int,
        source_a: nn.Linear,
        source_b: nn.Linear,
        utility: float,
        key: torch.Tensor | None = None,
        consolidate: bool = True,
    ) -> None:
        if slot < 0 or slot >= self.capacity:
            raise IndexError(f"memory slot {slot} outside capacity {self.capacity}")
        self.memory_A[slot].weight.copy_(source_a.weight.detach())
        self.memory_B[slot].weight.copy_(source_b.weight.detach())
        self.valid_slots[slot] = True
        self.slot_utility[slot] = max(0.0, float(utility))
        if key is None:
            key = self.current_key_ema
        key = key.detach().float().flatten()
        if key.numel() == self.slot_keys.shape[1]:
            norm = key.norm().clamp_min(1e-6)
            self.slot_keys[slot].copy_(key / norm)
        if consolidate:
            self._maybe_consolidate(source_a, source_b, utility)

    @torch.no_grad()
    def _maybe_consolidate(self, source_a: nn.Linear, source_b: nn.Linear, utility: float) -> None:
        """Promote a snapshot into the semantic tier only after recurrence."""
        if not self.recurrence_gate_enabled:
            return
        if int(self.current_recurrence_hits.item()) < self.recurrence_min_hits:
            return
        source_count = int(self.semantic_count.item())
        if not bool(self.semantic_valid.item()):
            self.semantic_A.weight.copy_(source_a.weight.detach())
            self.semantic_B.weight.copy_(source_b.weight.detach())
            self.semantic_valid.fill_(True)
            self.semantic_count.fill_(1)
            self.semantic_utility.fill_(max(0.0, float(utility)))
            return
        # Exponential consolidation keeps the semantic tier compact while
        # allowing recurrent tasks to refine rather than overwrite it.
        alpha = 1.0 if source_count <= 0 else max(0.05, min(1.0, self.semantic_decay))
        self.semantic_A.weight.mul_(1.0 - alpha).add_(source_a.weight.detach(), alpha=alpha)
        self.semantic_B.weight.mul_(1.0 - alpha).add_(source_b.weight.detach(), alpha=alpha)
        self.semantic_count.add_(1)
        self.semantic_utility.mul_(1.0 - alpha).add_(max(0.0, float(utility)) * alpha)

    def _should_read(self, x: torch.Tensor) -> bool:
        if not bool(self.valid_slots.any().item()):
            return False
        energy = x.detach().float().square().mean()
        previous = float(self.energy_ema.item())
        observations = int(self.energy_observations.item())
        with torch.no_grad():
            if observations == 0:
                self.energy_ema.copy_(energy)
            else:
                self.energy_ema.mul_(self.energy_ema_decay).add_(
                    energy * (1.0 - self.energy_ema_decay)
                )
            self.energy_observations.add_(1)
        if not self.energy_gate_enabled or observations < 8 or previous <= 0.0:
            return True
        return float(energy.item()) >= previous * self.energy_ratio

    @staticmethod
    def _signature(x: torch.Tensor) -> torch.Tensor:
        signature = x.detach().float().reshape(-1, x.shape[-1]).mean(dim=0)
        return signature / signature.norm().clamp_min(1e-6)

    @torch.no_grad()
    def _observe_recurrence(self, query: torch.Tensor) -> None:
        if not self.training:
            return
        query = self._signature(query)
        observations = int(self.current_key_observations.item())
        if observations == 0:
            self.current_key_ema.copy_(query)
        else:
            self.current_key_ema.mul_(0.95).add_(query, alpha=0.05)
            self.current_key_ema.div_(self.current_key_ema.norm().clamp_min(1e-6))
        self.current_key_observations.add_(1)
        valid_sub = self.subconscious_valid
        if bool(valid_sub.any()):
            sub_sim = torch.mv(self.subconscious_keys.float(), query).masked_fill(~valid_sub, -1.0)
            recurrence = int((sub_sim >= self.recurrence_similarity).sum().item())
            if recurrence:
                self.current_recurrence_hits.add_(recurrence)
            if recurrence >= self.recurrence_min_hits and bool(self.valid_slots.any()):
                slot_sim = torch.mv(self.slot_keys.float(), query)
                matches = self.valid_slots & (slot_sim >= self.recurrence_similarity)
                self.slot_recurrence[matches].add_(1.0)
        cursor = int(self.subconscious_cursor.item()) % self.subconscious_capacity
        self.subconscious_keys[cursor].copy_(query)
        self.subconscious_valid[cursor] = True
        self.subconscious_cursor.fill_((cursor + 1) % self.subconscious_capacity)

    def _active_slots(self, query: torch.Tensor) -> List[tuple[int, float]]:
        valid = self.valid_slots.nonzero(as_tuple=False).flatten()
        if valid.numel() == 0:
            return []
        similarities = torch.mv(self.slot_keys.float().index_select(0, valid), query)
        utilities = self.slot_utility.index_select(0, valid).clamp_min(1e-4)
        scores = similarities + utilities.log()
        k = min(self.memory_topk, int(valid.numel()))
        selected = torch.topk(scores, k=k, largest=True).indices
        selected_slots = valid.index_select(0, selected)
        weights = torch.softmax(scores.index_select(0, selected), dim=0)
        return [(int(slot), float(weight)) for slot, weight in zip(selected_slots.tolist(), weights.tolist())]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Historical adapters are a training-time regularizer/state-transfer
        # signal.  At evaluation, the current-task LoRA must remain identical
        # to the base inference path; enabling this residual is an explicit
        # ablation only and is disabled by default for fair scoring.
        if not self.training and not self.memory_inference_enabled:
            return x.new_zeros(*x.shape[:-1], self.memory_B[0].out_features)
        query = self._signature(x)
        self._observe_recurrence(x)
        if not self._should_read(x):
            if bool(self.valid_slots.any().item()):
                self.memory_skips.add_(1)
            return x.new_zeros(*x.shape[:-1], self.memory_B[0].out_features)
        slots = self._active_slots(query)
        if not slots:
            return x.new_zeros(*x.shape[:-1], self.memory_B[0].out_features)
        result = None
        for slot, weight in slots:
            contribution = self.memory_B[slot](self.memory_A[slot](x)) * (
                self.scaling * weight * self.memory_injection_scale
            )
            result = contribution if result is None else result + contribution
        if bool(self.semantic_valid.item()):
            best_similarity = float(torch.mv(self.slot_keys.float(), query).masked_fill(~self.valid_slots, -1.0).max().item())
            if best_similarity >= self.recurrence_similarity:
                semantic_weight = min(0.5, max(0.0, best_similarity))
                semantic = self.semantic_B(self.semantic_A(x)) * (
                    self.scaling * semantic_weight * self.memory_injection_scale
                )
                result = semantic if result is None else result + semantic
        self.memory_reads.add_(1)
        return result if result is not None else x.new_zeros(*x.shape[:-1], self.memory_B[0].out_features)


def _is_lora_linear(module: nn.Module) -> bool:
    return hasattr(module, "lora_A") and hasattr(module, "lora_B") and hasattr(module, "active_adapter")


def _adapter_name(module: nn.Module) -> str:
    active = getattr(module, "active_adapter", "default")
    if isinstance(active, (list, tuple)):
        active = active[0] if active else "default"
    return str(active)


def _iter_banks(model: nn.Module) -> Iterable[tuple[str, MistakeGatedMemoryBank]]:
    for name, module in model.named_modules():
        if isinstance(module, MistakeGatedMemoryBank):
            yield name, module


@CLMethodFactory.register("memory_split_mg")
class Memory_split_mgIntegration(CLIntegration):
    """Current-task LoRA with frozen task memories and modular mistake gates."""

    def __init__(self, config: Any):
        super().__init__(config)
        self.task_num = int(getattr(config, "task_num", 1))
        self.cur_task = int(getattr(config, "cur_task", 0))
        self.mistake_gate_enabled = bool(getattr(config, "mg_mistake_gate_enabled", True))
        self.energy_gate_enabled = bool(getattr(config, "mg_energy_gate_enabled", True))
        self.memory_gate_enabled = bool(getattr(config, "mg_memory_gate_enabled", True))
        self.loss_ema_decay = float(getattr(config, "mg_loss_ema_decay", 0.95))
        self.loss_margin = float(getattr(config, "mg_loss_margin", 0.05))
        self.warmup_batches = max(0, int(getattr(config, "mg_warmup_batches", 32)))
        self.soft_gate_enabled = bool(getattr(config, "mg_soft_gate_enabled", True))
        self.soft_gate_min_weight = float(getattr(config, "mg_soft_gate_min_weight", 0.5))
        self.soft_gate_max_weight = float(getattr(config, "mg_soft_gate_max_weight", 1.5))
        self.soft_gate_strength = float(getattr(config, "mg_soft_gate_strength", 1.0))
        self.memory_injection_scale = max(
            0.0, float(getattr(config, "mg_memory_injection_scale", 0.05))
        )
        self.memory_inference_enabled = bool(
            getattr(config, "mg_memory_inference_enabled", False)
        )
        if not 0.0 < self.soft_gate_min_weight <= self.soft_gate_max_weight:
            raise ValueError(
                "memory_split_mg requires 0 < mg_soft_gate_min_weight "
                "<= mg_soft_gate_max_weight"
            )
        self.memory_topk = max(1, int(getattr(config, "mg_memory_topk", 2)))
        self.energy_ratio = float(getattr(config, "mg_energy_ratio", 0.60))
        self.energy_ema_decay = float(getattr(config, "mg_energy_ema_decay", 0.95))
        self.utility_floor = float(getattr(config, "mg_utility_floor", 0.05))
        self.log_interval = max(1, int(getattr(config, "mg_log_interval", 50)))
        self.metrics = GateMetrics()
        self._incremental_load = bool(getattr(config, "previous_task_model_path", None))
        self._model_ref: nn.Module | None = None

    def initialize_model(self, model: nn.Module) -> None:
        self._model_ref = model
        for _, parameter in model.named_parameters():
            parameter.requires_grad_(False)
        self._setup_learning_lora(model)
        self._attach_memory_banks(model)
        print(
            "[memory_split_mg] initialized "
            f"mistake={self.mistake_gate_enabled} energy={self.energy_gate_enabled} "
            f"memory={self.memory_gate_enabled} topk={self.memory_topk} "
            f"soft_gate={self.soft_gate_enabled} "
            f"weight_range=[{self.soft_gate_min_weight:.2f},"
            f"{self.soft_gate_max_weight:.2f}]",
            flush=True,
        )

    def _setup_learning_lora(self, model: nn.Module) -> None:
        from PEFT import LoraConfig, get_peft_model

        config = LoraConfig(
            target_modules=collect_peft_target_linear_suffixes(model, self.config),
            r=int(getattr(self.config, "lora_r", 64)),
            lora_alpha=int(getattr(self.config, "lora_alpha", 128)),
            lora_dropout=float(getattr(self.config, "lora_dropout", 0.05)),
            bias="none",
            task_type="CAUSAL_LM",
            exclude_module_path_segments=self.peft_exclude_module_path_segments,
        )
        base = getattr(model, "_base_model", None)
        if base is not None:
            wrapped = get_peft_model(base, config)
            object.__setattr__(model, "_base_model", wrapped)
            model._modules["_base_model"] = wrapped
        else:
            get_peft_model(model, config)

    def _attach_memory_banks(self, model: nn.Module) -> None:
        base = getattr(model, "_base_model", None) or model
        for _, module in list(base.named_modules()):
            if not _is_lora_linear(module) or hasattr(module, "memory_split_mg_bank"):
                continue
            name = _adapter_name(module)
            if name not in module.lora_A or name not in module.lora_B:
                continue
            bank = MistakeGatedMemoryBank(
                module.in_features,
                module.out_features,
                int(module.r[name]),
                self.task_num,
                float(module.scaling[name]),
                memory_topk=self.memory_topk if self.memory_gate_enabled else self.task_num,
                energy_gate_enabled=self.energy_gate_enabled,
                energy_ratio=self.energy_ratio,
                energy_ema_decay=self.energy_ema_decay,
                recurrence_gate_enabled=bool(getattr(self.config, "mg_recurrence_gate_enabled", True)),
                recurrence_similarity=float(getattr(self.config, "mg_recurrence_similarity", 0.70)),
                recurrence_min_hits=int(getattr(self.config, "mg_recurrence_min_hits", 3)),
                subconscious_capacity=int(getattr(self.config, "mg_subconscious_capacity", 16)),
                semantic_decay=float(getattr(self.config, "mg_semantic_decay", 0.50)),
                memory_injection_scale=self.memory_injection_scale,
                memory_inference_enabled=self.memory_inference_enabled,
            )
            bank.to(device=module.weight.device, dtype=module.weight.dtype)
            module.add_module("memory_split_mg_bank", bank)
            module.register_forward_hook(self._memory_forward_hook)

    @staticmethod
    def _memory_forward_hook(module: nn.Module, inputs: tuple, output: torch.Tensor) -> torch.Tensor:
        if not inputs or not hasattr(module, "memory_split_mg_bank"):
            return output
        memory = module.memory_split_mg_bank(inputs[0])
        return output + memory.to(dtype=output.dtype, device=output.device)

    def _iter_lora_layers(self, model: nn.Module):
        base = getattr(model, "_base_model", None) or model
        for module in base.modules():
            if _is_lora_linear(module) and hasattr(module, "memory_split_mg_bank"):
                yield module

    @staticmethod
    def _reset_learning_adapter(module: nn.Module) -> None:
        name = _adapter_name(module)
        with torch.no_grad():
            module.lora_A[name].reset_parameters()
            module.lora_B[name].weight.zero_()

    @torch.no_grad()
    def _promote_learning_adapter(self, model: nn.Module, slot: int, utility: float) -> None:
        for module in self._iter_lora_layers(model):
            name = _adapter_name(module)
            module.memory_split_mg_bank.store(
                int(slot), module.lora_A[name], module.lora_B[name], utility,
                key=module.memory_split_mg_bank.current_key_ema,
            )

    @staticmethod
    def _distributed_mean(value: torch.Tensor) -> float:
        result = value.detach().float().clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(result, op=dist.ReduceOp.SUM)
            result.div_(dist.get_world_size())
        return float(result.item())

    def _soft_gate_weight(self, loss: torch.Tensor) -> float:
        score = self._distributed_mean(loss)
        metrics = self.metrics
        baseline = metrics.loss_ema
        warmup = metrics.micro_batches < self.warmup_batches
        mistake = warmup or not self.mistake_gate_enabled or score > baseline * (1.0 + self.loss_margin)

        weight = 1.0
        if (
            self.mistake_gate_enabled
            and self.soft_gate_enabled
            and not warmup
            and baseline > 1e-12
        ):
            relative_delta = score / baseline - 1.0
            # Keep a small neutral band around the EMA.  Outside it, scale the
            # deviation continuously and clamp it so easy batches still learn
            # and hard batches cannot destabilise optimization.
            if abs(relative_delta) <= self.loss_margin:
                adjusted_delta = 0.0
            elif relative_delta > 0.0:
                adjusted_delta = relative_delta - self.loss_margin
            else:
                adjusted_delta = relative_delta + self.loss_margin
            weight = 1.0 + self.soft_gate_strength * adjusted_delta
            weight = max(self.soft_gate_min_weight, min(self.soft_gate_max_weight, weight))

        if metrics.micro_batches == 0:
            metrics.loss_ema = score
        else:
            metrics.loss_ema = self.loss_ema_decay * baseline + (1.0 - self.loss_ema_decay) * score
        metrics.micro_batches += 1
        metrics.last_loss = score
        metrics.last_soft_weight = weight
        metrics.soft_weight_sum += weight
        if metrics.micro_batches == 1:
            metrics.soft_weight_min = weight
            metrics.soft_weight_max = weight
        else:
            metrics.soft_weight_min = min(metrics.soft_weight_min, weight)
            metrics.soft_weight_max = max(metrics.soft_weight_max, weight)
        if mistake:
            metrics.mistake_batches += 1
        return weight

    def on_input_prep(self, model, args: tuple, kwargs: dict, context: CLContext) -> None:
        return

    def on_forward_start(self, model, context: CLContext) -> None:
        return

    def on_forward_end(self, model, outputs: Any, context: CLContext) -> Any:
        loss = getattr(outputs, "loss", None)
        if not getattr(model, "training", False) or not isinstance(loss, torch.Tensor):
            return outputs
        soft_weight = self._soft_gate_weight(loss)
        outputs.loss = loss * soft_weight
        if self.metrics.micro_batches % self.log_interval == 0:
            print(
                "[memory_split_mg] gate "
                f"batch={self.metrics.micro_batches} "
                f"raw_loss={self.metrics.last_loss:.4f} "
                f"ema={self.metrics.loss_ema:.4f} "
                f"soft_weight={self.metrics.last_soft_weight:.4f}",
                flush=True,
            )
        return outputs

    def on_task_end(self, model: nn.Module, context: CLContext, task_id: int) -> None:
        # The current adapter stays in the ordinary PEFT checkpoint.  It is promoted
        # only when the next task loads that checkpoint, preventing duplicate reads.
        print(
            "[memory_split_mg] task complete "
            f"task={task_id} update_rate={self.metrics.update_rate:.3f} "
            f"mistake_rate={self.metrics.mistake_rate:.3f} "
            f"mean_soft_weight={self.metrics.mean_soft_weight:.3f}",
            flush=True,
        )

    def _bank_summary(self, model: nn.Module) -> Dict[str, int]:
        banks = list(_iter_banks(model))
        return {
            "layers": len(banks),
            "valid_slots": sum(int(bank.valid_slots.sum().item()) for _, bank in banks),
            "memory_reads": sum(int(bank.memory_reads.item()) for _, bank in banks),
            "memory_skips": sum(int(bank.memory_skips.item()) for _, bank in banks),
        }

    def get_inference_config(self) -> Dict[str, Any]:
        return {
            "method": "memory_split_mg",
            "inspiration": "RecMem-ACL2026-Findings-adaptation",
            "mistake_gate": self.mistake_gate_enabled,
            "soft_gate": self.soft_gate_enabled,
            "soft_gate_min_weight": self.soft_gate_min_weight,
            "soft_gate_max_weight": self.soft_gate_max_weight,
            "soft_gate_strength": self.soft_gate_strength,
            "energy_gate": self.energy_gate_enabled,
            "memory_gate": self.memory_gate_enabled,
            "recurrence_gate": bool(getattr(self.config, "mg_recurrence_gate_enabled", True)),
            "recurrence_similarity": float(getattr(self.config, "mg_recurrence_similarity", 0.70)),
            "recurrence_min_hits": int(getattr(self.config, "mg_recurrence_min_hits", 3)),
            "memory_topk": self.memory_topk,
            "memory_injection_scale": self.memory_injection_scale,
            "memory_inference_enabled": self.memory_inference_enabled,
        }

    def save_extra_state(self, output_dir: str, model=None) -> bool:
        root = model if model is not None else self._model_ref
        if root is None:
            return False
        os.makedirs(output_dir, exist_ok=True)
        payload = {
            "version": 2,
            "task_num": self.task_num,
            "cur_task": self.cur_task,
            "metrics": asdict(self.metrics),
            "banks": {
                name: {key: value.detach().cpu().clone() for key, value in bank.state_dict().items()}
                for name, bank in _iter_banks(root)
            },
        }
        torch.save(payload, os.path.join(output_dir, _STATE_FILE))
        report = {
            "method": "memory_split_mg",
            "task": self.cur_task,
            "gate_metrics": {
                **asdict(self.metrics),
                "mistake_rate": self.metrics.mistake_rate,
                "update_rate": self.metrics.update_rate,
                "mean_soft_weight": self.metrics.mean_soft_weight,
            },
            "memory": self._bank_summary(root),
            "ablation": self.get_inference_config(),
        }
        with open(os.path.join(output_dir, _METRICS_FILE), "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=True, indent=2)
        print(
            f"[memory_split_mg] saved {_STATE_FILE} and {_METRICS_FILE}: {report['memory']}",
            flush=True,
        )
        return True

    def load_extra_state(self, load_dir: str, model=None) -> bool:
        path = os.path.join(load_dir, _STATE_FILE)
        if not os.path.isfile(path) or model is None:
            return False
        payload = torch.load(path, map_location="cpu")
        if not isinstance(payload, dict):
            return False
        banks = dict(_iter_banks(model))
        loaded = 0
        for name, state in payload.get("banks", {}).items():
            bank = banks.get(name)
            if bank is None or not isinstance(state, dict):
                continue
            bank.load_state_dict(state, strict=False)
            loaded += 1
        prior_metrics = payload.get("metrics")
        if isinstance(prior_metrics, dict):
            for field_name in GateMetrics.__dataclass_fields__:
                if field_name in prior_metrics:
                    setattr(self.metrics, field_name, type(getattr(self.metrics, field_name))(prior_metrics[field_name]))
        if self._incremental_load and self.cur_task > 0:
            utility = max(self.utility_floor, self.metrics.mistake_rate)
            self._promote_learning_adapter(model, self.cur_task - 1, utility)
            for module in self._iter_lora_layers(model):
                self._reset_learning_adapter(module)
                bank = module.memory_split_mg_bank
                bank.current_key_ema.zero_()
                bank.current_key_observations.zero_()
                bank.current_recurrence_hits.zero_()
                bank.subconscious_valid.zero_()
                bank.subconscious_cursor.zero_()
            self.metrics = GateMetrics()
            print(
                "[memory_split_mg] promoted previous learning adapter "
                f"to frozen slot={self.cur_task - 1} utility={utility:.3f}",
                flush=True,
            )
        return loaded > 0
