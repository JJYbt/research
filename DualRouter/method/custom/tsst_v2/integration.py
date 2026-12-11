from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import torch

from backbone.shared.peft_llm_targets import collect_peft_target_linear_suffixes
from method.base.context import CLContext
from method.base.peft_extension import register_peft_extension
from method.custom.same.integration import SameIntegration
from method.factory import CLMethodFactory


_PEFT_EXT_REGISTERED = False


def _tsst_v2_linear_module_types():
    from PEFT.tuners.custom.tsst_v2 import TSSTV2Linear

    types = [TSSTV2Linear]
    try:
        from PEFT.tuners.custom.tsst_v2 import TSSTV2Linear8bitLt

        types.append(TSSTV2Linear8bitLt)
    except ImportError:
        pass
    return tuple(types)


def _is_tsst_v2_linear(module: Any) -> bool:
    return isinstance(module, _tsst_v2_linear_module_types())


def ensure_tsst_v2_peft_extension_registered() -> None:
    global _PEFT_EXT_REGISTERED
    if _PEFT_EXT_REGISTERED:
        return
    from PEFT.tuners.custom.tsst_v2 import TSSTV2Config, TSSTV2Model

    register_peft_extension(
        # The bundled PEFT serializer has an allow-list and already supports
        # MOE_LORA_SAME.  Override that runtime mapping only in a tsst_v2
        # process; the manifest remains the cross-task version guard.
        peft_type="MOE_LORA_SAME",
        config_cls=TSSTV2Config,
        tuner_model_cls=TSSTV2Model,
    )
    _PEFT_EXT_REGISTERED = True


@CLMethodFactory.register("tsst_v2")
class Tsst_v2Integration(SameIntegration):
    """SAME experts with spectral memory retrieval and task residual routing."""

    _TSST_V2_MEMORY_MARKERS = (
        "tsst_v2_memory_",
        "tsst_v2_last_consolidated_task_",
        "tsst_v2_state_version_",
    )
    _CROSS_TASK_BUFFER_MARKERS = (
        *SameIntegration._CROSS_TASK_BUFFER_MARKERS,
        *_TSST_V2_MEMORY_MARKERS,
    )

    def __init__(self, config: Any):
        super().__init__(config)
        self.memory_capacity = int(getattr(config, "tsst_v2_memory_capacity", 4))
        self.retrieval_top_k = int(getattr(config, "tsst_v2_retrieval_top_k", 2))
        self.key_rank = int(getattr(config, "tsst_v2_key_rank", 8))
        self.key_temperature = float(getattr(config, "tsst_v2_key_temperature", 0.20))
        self.gate_max = float(getattr(config, "tsst_v2_gate_max", 0.35))
        self.prior_strength = float(getattr(config, "tsst_v2_prior_strength", 0.25))
        self.residual_scale = float(getattr(config, "tsst_v2_residual_scale", 1.0))
        self.memory_decay = float(getattr(config, "tsst_v2_memory_decay", 0.90))
        self.key_merge_threshold = float(
            getattr(config, "tsst_v2_key_merge_threshold", 0.90)
        )
        self.value_merge_threshold = float(
            getattr(config, "tsst_v2_value_merge_threshold", 0.85)
        )
        self.gate_sample_size = int(getattr(config, "tsst_v2_gate_sample_size", 128))
        self.process_reserve_gb = float(
            getattr(config, "tsst_v2_process_reserve_gb", 2.0)
        )
        if self.process_reserve_gb < 0:
            raise ValueError("tsst_v2_process_reserve_gb must be non-negative")
        # Plain attribute by design: never registered in the model state or
        # written to checkpoints.  It is allocated once per distributed rank.
        self._tsst_v2_process_reserve = None

    def configure_training_logging(
        self, *, args: Any, state: Any, optimizer: Any = None, lr_scheduler: Any = None
    ) -> None:
        super().configure_training_logging(
            args=args,
            state=state,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
        )
        if (
            self.process_reserve_gb <= 0
            or self._tsst_v2_process_reserve is not None
            or not torch.cuda.is_available()
        ):
            return
        reserve_bytes = int(self.process_reserve_gb * (1024**3))
        try:
            reserve = torch.empty(
                reserve_bytes,
                dtype=torch.uint8,
                device=torch.device("cuda", torch.cuda.current_device()),
            )
            reserve.zero_()
        except RuntimeError as exc:
            raise RuntimeError(
                f"TSST v2 could not allocate the configured in-process GPU reserve "
                f"({self.process_reserve_gb:.2f} GiB)"
            ) from exc
        self._tsst_v2_process_reserve = reserve
        print(
            f"TSST_V2_PROCESS_RESERVE_READY gb={self.process_reserve_gb:.2f} "
            f"device={torch.cuda.current_device()}",
            flush=True,
        )

    def _matches_peft_expert_layer(self, module: Any) -> bool:
        # RouterIntegration's class-name matcher recognizes SAMELinear only.
        # V2 subclasses have different names, so without this override the
        # input-derived CLIP expert prior never reaches their forward path.
        # Match by type to cover dense and optional 8-bit v2 layers equally.
        # No benchmark task id or target answer is used for inference routing.
        return _is_tsst_v2_linear(module)

    def carry_buffer_markers(self) -> tuple[str, ...]:
        # Periodic checkpoint resume needs task accumulators as well as memory.
        return (*super().carry_buffer_markers(), "tsst_v2_")

    def _setup_same_lora(self, model) -> None:
        ensure_tsst_v2_peft_extension_registered()
        from PEFT import get_peft_model
        from PEFT.tuners.custom.tsst_v2 import TSSTV2Config

        target_modules = self._find_target_modules(model)
        peft_config = TSSTV2Config(
            target_modules=target_modules,
            r=int(getattr(self.config, "lora_r", 64)),
            lora_alpha=int(getattr(self.config, "lora_alpha", 128)),
            lora_dropout=float(getattr(self.config, "lora_dropout", 0.05)),
            expert_num=self.task_num,
            cur_task=int(getattr(self.config, "cur_task", self.cur_task)),
            tau_score=float(getattr(self.config, "tau_score", 1)),
            curvature_mu=float(getattr(self.config, "curvature_mu", 0.9)),
            window_size=int(getattr(self.config, "window_size", 3)),
            max_components=int(getattr(self.config, "max_components", 64)),
            cumulative_energy_ratio=float(
                getattr(self.config, "cumulative_energy_ratio", 0.9)
            ),
            tsst_arch_enabled=False,
            tsst_v2_memory_capacity=self.memory_capacity,
            tsst_v2_retrieval_top_k=self.retrieval_top_k,
            tsst_v2_key_rank=self.key_rank,
            tsst_v2_key_temperature=self.key_temperature,
            tsst_v2_gate_max=self.gate_max,
            tsst_v2_prior_strength=self.prior_strength,
            tsst_v2_residual_scale=self.residual_scale,
            tsst_v2_memory_decay=self.memory_decay,
            tsst_v2_key_merge_threshold=self.key_merge_threshold,
            tsst_v2_value_merge_threshold=self.value_merge_threshold,
            tsst_v2_gate_sample_size=self.gate_sample_size,
            task_type="CAUSAL_LM",
            exclude_module_path_segments=self.peft_exclude_module_path_segments,
        )

        base_model = getattr(model, "_base_model", None)
        if base_model is not None:
            peft_model = get_peft_model(base_model, peft_config)
            object.__setattr__(model, "_base_model", peft_model)
            if hasattr(model, "_modules"):
                model._modules["_base_model"] = peft_model
        else:
            get_peft_model(model, peft_config)

    def _find_target_modules(self, model) -> List[str]:
        return collect_peft_target_linear_suffixes(model, self.config)

    def initialize_model(self, model) -> None:
        super().initialize_model(model)
        layers = [module for module in model.modules() if _is_tsst_v2_linear(module)]
        if not layers:
            raise RuntimeError("TSST v2 did not create any v2 linear layers")
        for module in layers:
            adapter = module.active_adapter
            if isinstance(adapter, (list, tuple)):
                adapter = adapter[0] if adapter else None
            if not isinstance(adapter, str):
                raise RuntimeError("TSST v2 layer has no active adapter")
            if hasattr(module, f"tsst_slow_router_weight_{adapter}"):
                raise RuntimeError("TSST v2 unexpectedly contains TSST-v1 buffers")
            version = getattr(module, f"tsst_v2_state_version_{adapter}", None)
            if not isinstance(version, torch.Tensor) or int(version.item()) != 2:
                raise RuntimeError("TSST v2 layer state version is missing or invalid")

    def on_task_end(self, model, context: CLContext, task_id: int) -> None:
        # Snapshot SAME covariance first; then commit the effective v2 router and
        # reset the trainable router tensor to a clean next-task residual.
        super().on_task_end(model, context, task_id)
        consolidated = 0
        valid_counts = []
        for module in model.modules():
            if not _is_tsst_v2_linear(module):
                continue
            adapter = module.active_adapter
            if isinstance(adapter, (list, tuple)):
                adapter = adapter[0] if adapter else None
            if not isinstance(adapter, str):
                continue
            if module.consolidate_tsst_v2_state(adapter, int(task_id)):
                consolidated += 1
            valid_counts.append(
                int(getattr(module, f"tsst_v2_memory_valid_{adapter}").sum().item())
            )
            if int(getattr(module, f"tsst_v2_last_consolidated_task_{adapter}").item()) != int(
                task_id
            ):
                raise RuntimeError("TSST v2 task marker was not committed")
            if not torch.equal(
                module.lora_router[adapter].weight.detach(),
                torch.zeros_like(module.lora_router[adapter].weight.detach()),
            ):
                raise RuntimeError("TSST v2 residual router was not reset after consolidation")
        if consolidated == 0 or not valid_counts or min(valid_counts) < 1:
            raise RuntimeError(
                f"TSST v2 consolidation failed for task={task_id}: "
                f"layers={consolidated}, valid_counts={sorted(set(valid_counts))}"
            )

    def diagnostics(self, model: Any) -> Dict[str, Any]:
        payload = super().diagnostics(model)
        payload["architecture"] = {
            "name": "tsst_v2_spectral_memory_residual_router",
            "state_version": 2,
            "trainable_parameter_increase": 0,
            "memory_capacity": self.memory_capacity,
            "retrieval_top_k": self.retrieval_top_k,
            "key_rank": self.key_rank,
            "key_temperature": self.key_temperature,
            "gate_max": self.gate_max,
            "prior_strength": self.prior_strength,
            "residual_scale": self.residual_scale,
            "memory_decay": self.memory_decay,
            "key_merge_threshold": self.key_merge_threshold,
            "value_merge_threshold": self.value_merge_threshold,
            "process_reserve_gb": self.process_reserve_gb,
        }
        for name, module in model.named_modules():
            if not _is_tsst_v2_linear(module) or name not in payload.get("layers", {}):
                continue
            adapter = module.active_adapter
            if isinstance(adapter, (list, tuple)):
                adapter = adapter[0] if adapter else None
            if not isinstance(adapter, str):
                continue
            stats = getattr(module, "_same_diag", {})
            observations = int(stats.get("tsst_v2_retrieval_count", 0))
            valid = getattr(module, f"tsst_v2_memory_valid_{adapter}")
            payload["layers"][name]["tsst_v2"] = {
                "memory_size": int(valid.sum().item()),
                "memory_capacity": int(valid.numel()),
                "task_ids": [
                    int(value)
                    for value in getattr(module, f"tsst_v2_memory_task_id_{adapter}")[valid]
                    .detach()
                    .cpu()
                    .tolist()
                ],
                "retrieval_observations": observations,
                "mean_retrieval_confidence": (
                    float(stats.get("tsst_v2_retrieval_confidence_sum", 0.0)) / observations
                    if observations
                    else 0.0
                ),
                "mean_residual_coefficient": (
                    float(stats.get("tsst_v2_residual_coeff_sum", 0.0)) / observations
                    if observations
                    else 1.0
                ),
                "slot_top1_counts": [
                    int(value) for value in stats.get("tsst_v2_slot_top1_counts", [])
                ],
            }
        return payload

    def save_extra_state(self, output_dir: str, model=None) -> bool:
        saved = super().save_extra_state(output_dir, model=model)
        root = model if model is not None else getattr(self, "_model_ref", None)
        if root is not None:
            os.makedirs(output_dir, exist_ok=True)
            with open(
                os.path.join(output_dir, "tsst_v2_architecture.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(self.diagnostics(root), handle, ensure_ascii=True, indent=2)
        return saved

    def load_extra_state(self, load_dir: str, model=None) -> bool:
        manifest = os.path.join(load_dir, "tsst_v2_architecture.json")
        if not os.path.isfile(manifest):
            raise RuntimeError(
                f"TSST v2 refuses a non-v2 checkpoint: missing {manifest}. "
                "Use a tsst_v2 output directory."
            )
        with open(manifest, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        architecture = payload.get("architecture", {}) if isinstance(payload, dict) else {}
        if architecture.get("state_version") != 2:
            raise RuntimeError(f"TSST v2 checkpoint version mismatch under {load_dir}")
        return super().load_extra_state(load_dir, model=model)


__all__ = [
    "Tsst_v2Integration",
    "ensure_tsst_v2_peft_extension_registered",
]
