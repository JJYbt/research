from __future__ import annotations

import json
import os
from typing import Any, Dict

import torch

from method.base.context import CLContext
from method.custom.same.integration import (
    SameIntegration,
    _is_same_linear,
    ensure_peft_extension_registered,
)
from method.factory import CLMethodFactory


@CLMethodFactory.register("tsst")
class TsstIntegration(SameIntegration):
    """SAME with a slow EMA router fused into every layer's forward route."""

    _TSST_BUFFER_MARKERS = (
        "tsst_slow_router_weight_",
        "tsst_long_importance_",
        "tsst_history_count_",
        "tsst_slow_valid_",
    )
    _CROSS_TASK_BUFFER_MARKERS = (
        *SameIntegration._CROSS_TASK_BUFFER_MARKERS,
        *_TSST_BUFFER_MARKERS,
    )

    def __init__(self, config: Any):
        super().__init__(config)
        self.slow_decay = float(getattr(config, "tsst_slow_decay", 0.9))
        self.gate_max = float(getattr(config, "tsst_gate_max", 0.35))
        self.slow_temperature = float(getattr(config, "tsst_slow_temperature", 1.0))
        self.prior_strength = float(getattr(config, "tsst_prior_strength", 0.25))
        self.gate_sample_size = int(getattr(config, "tsst_gate_sample_size", 128))
        if not 0.0 <= self.slow_decay < 1.0:
            raise ValueError("tsst_slow_decay must be in [0, 1)")
        if not 0.0 <= self.gate_max <= 1.0:
            raise ValueError("tsst_gate_max must be in [0, 1]")
        if self.slow_temperature <= 0.0:
            raise ValueError("tsst_slow_temperature must be positive")
        if self.prior_strength < 0.0:
            raise ValueError("tsst_prior_strength must be non-negative")
        if self.gate_sample_size < 1:
            raise ValueError("tsst_gate_sample_size must be at least 1")

    def carry_buffer_markers(self) -> tuple[str, ...]:
        return (*super().carry_buffer_markers(), *self._TSST_BUFFER_MARKERS)

    def initialize_model(self, model) -> None:
        if not bool(getattr(self.config, "tsst_arch_enabled", False)):
            raise RuntimeError("TSST requires tsst_arch_enabled=True")
        super().initialize_model(model)
        layers = [module for module in model.modules() if _is_same_linear(module)]
        if not layers:
            raise RuntimeError("TSST did not create any SAME linear layers")
        for module in layers:
            adapter = module.active_adapter
            if isinstance(adapter, (list, tuple)):
                adapter = adapter[0] if adapter else None
            if not isinstance(adapter, str) or not hasattr(
                module, f"tsst_slow_router_weight_{adapter}"
            ):
                raise RuntimeError("TSST slow-router buffers are missing from a SAME layer")

    def on_task_end(self, model, context: CLContext, task_id: int) -> None:
        # SAME snapshots the task covariance first; TSST then commits the fast
        # router and expert importance to its long-timescale buffers.
        super().on_task_end(model, context, task_id)
        consolidated = 0
        counts = []
        for module in model.modules():
            if not _is_same_linear(module):
                continue
            adapter = module.active_adapter
            if isinstance(adapter, (list, tuple)):
                adapter = adapter[0] if adapter else None
            if not isinstance(adapter, str):
                continue
            if module.consolidate_tsst_slow_state(adapter):
                consolidated += 1
                counts.append(
                    int(getattr(module, f"tsst_history_count_{adapter}").detach().cpu().item())
                )
        expected = int(task_id) + 1
        if consolidated == 0 or not counts or any(value != expected for value in counts):
            raise RuntimeError(
                f"TSST consolidation failed for task={task_id}: "
                f"layers={consolidated}, history_counts={sorted(set(counts))}"
            )

    def diagnostics(self, model: Any) -> Dict[str, Any]:
        payload = super().diagnostics(model)
        payload["architecture"] = {
            "name": "two_timescale_same_router",
            "trainable_parameter_increase": 0,
            "slow_decay": self.slow_decay,
            "gate_max": self.gate_max,
            "slow_temperature": self.slow_temperature,
            "prior_strength": self.prior_strength,
            "gate_sample_size": self.gate_sample_size,
        }
        for name, module in model.named_modules():
            if not _is_same_linear(module) or name not in payload.get("layers", {}):
                continue
            stats = getattr(module, "_same_diag", {})
            gate_count = int(stats.get("tsst_gate_count", 0))
            adapter = module.active_adapter
            if isinstance(adapter, (list, tuple)):
                adapter = adapter[0] if adapter else None
            history_count = None
            slow_valid = None
            if isinstance(adapter, str):
                history_count = int(
                    getattr(module, f"tsst_history_count_{adapter}").detach().cpu().item()
                )
                slow_valid = bool(
                    getattr(module, f"tsst_slow_valid_{adapter}").detach().cpu().item()
                )
            payload["layers"][name]["tsst"] = {
                "mean_gate": (
                    float(stats.get("tsst_gate_sum", 0.0)) / gate_count
                    if gate_count else 0.0
                ),
                "gate_observations": gate_count,
                "slow_top1_counts": [
                    int(value) for value in stats.get("tsst_slow_top1_counts", [])
                ],
                "history_count": history_count,
                "slow_valid": slow_valid,
            }
        return payload

    def save_extra_state(self, output_dir: str, model=None) -> bool:
        saved = super().save_extra_state(output_dir, model=model)
        root = model if model is not None else getattr(self, "_model_ref", None)
        if root is not None:
            os.makedirs(output_dir, exist_ok=True)
            with open(os.path.join(output_dir, "tsst_architecture.json"), "w", encoding="utf-8") as handle:
                json.dump(self.diagnostics(root), handle, ensure_ascii=True, indent=2)
        return saved


__all__ = ["TsstIntegration", "ensure_peft_extension_registered"]

