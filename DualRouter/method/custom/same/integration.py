from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

import torch

from method.base.context import CLContext
from method.custom.specialized_integration import RouterIntegration
from method.base.peft_extension import register_peft_extension
from backbone.shared.peft_llm_targets import collect_peft_target_linear_suffixes
from method.factory import CLMethodFactory

_PEFT_EXT_REGISTERED = False


def _same_linear_module_types():
    from PEFT.tuners.custom.same import SAMELinear

    types = [SAMELinear]
    try:
        from PEFT.tuners.custom.same import SAMELinear8bitLt

        types.append(SAMELinear8bitLt)
    except ImportError:
        pass
    return tuple(types)


def _is_same_linear(module: Any) -> bool:
    return isinstance(module, _same_linear_module_types())

def ensure_peft_extension_registered() -> None:
    global _PEFT_EXT_REGISTERED
    if _PEFT_EXT_REGISTERED:
        return

    from PEFT.tuners.custom.same import SAMEConfig, SAMEModel

    register_peft_extension(
        peft_type="MOE_LORA_SAME",
        config_cls=SAMEConfig,
        tuner_model_cls=SAMEModel,
    )
    _PEFT_EXT_REGISTERED = True


@CLMethodFactory.register("same")
class SameIntegration(RouterIntegration):
    _RUNTIME_STATE_PREFIX = "__same_runtime__."
    _CROSS_TASK_BUFFER_MARKERS = (
        "cov_U_prev",
        "cov_S_prev",
        "importance",
        "cov_prev_valid",
    )

    def carry_buffer_markers(self) -> tuple[str, ...]:
        """SAME buffers required for an exact same-task resume."""
        return (
            "cov_U_",
            "cov_S_",
            "cov_alpha_",
            "utilization_",
            "importance_",
            "expert_masks_",
            "cov_prev_valid_",
        )

    @staticmethod
    def _is_same_task_checkpoint(load_dir: str) -> bool:
        return os.path.basename(os.path.normpath(load_dir)).startswith("checkpoint-")

    def initialize_model(self, model) -> None:
        super().initialize_model(model)
        self._same_diag_inputs = {
            "batches": 0,
            "with_images": 0,
            "input_token_count": 0,
            "image_ndims": {},
        }
        self._same_training_log_path: Optional[str] = None
        self._same_training_output_dir: Optional[str] = None
        self._same_training_prev: Dict[str, Dict[str, Any]] = {}
        self._same_training_records = 0
        self._same_training_loss_sum = 0.0
        self._same_training_loss_min: Optional[float] = None
        self._same_training_loss_last: Optional[float] = None
        self._same_training_peak_reserved_mb = 0.0
        self._same_training_route_top1_total = [0 for _ in range(self.task_num)]
        self._same_training_route_mass_total = [0.0 for _ in range(self.task_num)]
        for _, p in model.named_parameters():
            p.requires_grad = False

        self._setup_same_lora(model)
        self.sync_same_cur_task(model)

    def sync_same_cur_task(self, model: Any) -> None:
        ct = int(getattr(self.config, "cur_task", self.cur_task))
        self.cur_task = ct
        for m in model.modules():
            if _is_same_linear(m):
                m.cur_task = ct

    def _any_same_cov_prev_valid(self, model: Any) -> bool:
        for m in model.modules():
            if not _is_same_linear(m):
                continue
            adapter = getattr(m, "active_adapter", None)
            if isinstance(adapter, (list, tuple)) and adapter:
                adapter = adapter[0]
            if not isinstance(adapter, str) or not adapter:
                continue
            buf = getattr(m, f"cov_prev_valid_{adapter}", None)
            if (
                buf is not None
                and isinstance(buf, torch.Tensor)
                and buf.numel() == 1
                and bool(buf.detach().cpu().item())
            ):
                return True
        return False

    def _reconcile_cov_prev_valid_buffers(self, model: Any) -> None:
        for m in model.modules():
            if not _is_same_linear(m):
                continue
            adapter = getattr(m, "active_adapter", None)
            if isinstance(adapter, (list, tuple)) and adapter:
                adapter = adapter[0]
            if not isinstance(adapter, str) or not adapter:
                continue
            buf = getattr(m, f"cov_prev_valid_{adapter}", None)
            s_prev = getattr(m, f"cov_S_prev_{adapter}", None)
            if buf is None or s_prev is None:
                continue
            if not isinstance(buf, torch.Tensor) or buf.numel() != 1:
                continue
            if bool(buf.detach().cpu().item()):
                continue
            energy = (s_prev.detach().float() ** 2).sum().item()
            if energy > 1e-12:
                setattr(
                    m,
                    f"cov_prev_valid_{adapter}",
                    torch.tensor(True, device=buf.device, dtype=buf.dtype),
                )

    def on_forward_start(self, model, context: CLContext) -> None:
        return

    def on_forward_end(self, model, outputs: Any, context: CLContext) -> Any:
        """After first training forward on task>=1, snapshot prev cov if checkpoint left all flags False."""
        ct = int(getattr(self.config, "cur_task", getattr(self, "cur_task", 0)))
        if (
            ct >= 1
            and getattr(model, "training", False)
            and not getattr(self, "_same_fwd_bootstrap_done", False)
        ):
            if not self._any_same_cov_prev_valid(model):
                self._snapshot_same_carry_buffers(model)
            self._same_fwd_bootstrap_done = True
        return outputs

    def on_input_prep(self, model, args: tuple, kwargs: dict, context: CLContext) -> None:
        """Run prototype routing, then collect read-only input diagnostics."""
        super().on_input_prep(model, args, kwargs, context)
        self._same_diag_inputs["batches"] += 1
        input_ids = args[0] if args else None
        images = kwargs.get("images") if isinstance(kwargs, dict) else None
        if isinstance(input_ids, torch.Tensor):
            self._same_diag_inputs["input_token_count"] += int(input_ids.numel())
        if images is not None:
            self._same_diag_inputs["with_images"] += 1
            ndim = str(getattr(images, "ndim", "unknown"))
            counts = self._same_diag_inputs["image_ndims"]
            counts[ndim] = int(counts.get(ndim, 0)) + 1

    def _setup_same_lora(self, model) -> None:
        ensure_peft_extension_registered()
        from PEFT import get_peft_model
        from PEFT.tuners.custom.same import SAMEConfig

        target_modules = self._find_target_modules(model)

        peft_config = SAMEConfig(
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
            cumulative_energy_ratio=float(getattr(self.config, "cumulative_energy_ratio", 0.9)),
            tsst_arch_enabled=bool(getattr(self.config, "tsst_arch_enabled", False)),
            tsst_slow_decay=float(getattr(self.config, "tsst_slow_decay", 0.9)),
            tsst_gate_max=float(getattr(self.config, "tsst_gate_max", 0.35)),
            tsst_slow_temperature=float(getattr(self.config, "tsst_slow_temperature", 1.0)),
            tsst_prior_strength=float(getattr(self.config, "tsst_prior_strength", 0.25)),
            tsst_gate_sample_size=int(getattr(self.config, "tsst_gate_sample_size", 128)),
            task_type="CAUSAL_LM",
            exclude_module_path_segments=self.peft_exclude_module_path_segments,
        )

        _base_model = getattr(model, "_base_model", None)
        if _base_model is not None:
            peft_model = get_peft_model(_base_model, peft_config)
            object.__setattr__(model, "_base_model", peft_model)
            if hasattr(model, "_modules"):
                model._modules["_base_model"] = peft_model
        else:
            get_peft_model(model, peft_config)

    def _find_target_modules(self, model) -> List[str]:
        return collect_peft_target_linear_suffixes(model, self.config)

    def on_step_end(self, model, context: CLContext, loss: Optional[torch.Tensor] = None) -> None:
        if self._same_training_log_path is None:
            return

        record = self._training_step_record(model, loss)
        with open(self._same_training_log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")

        self._same_training_records += 1
        loss_value = record.get("loss")
        if isinstance(loss_value, (int, float)):
            self._same_training_loss_sum += float(loss_value)
            self._same_training_loss_min = (
                float(loss_value)
                if self._same_training_loss_min is None
                else min(self._same_training_loss_min, float(loss_value))
            )
            self._same_training_loss_last = float(loss_value)
        memory = record.get("gpu_memory_mb", {})
        if isinstance(memory, dict):
            self._same_training_peak_reserved_mb = max(
                self._same_training_peak_reserved_mb,
                float(memory.get("reserved", 0.0)),
            )
        routing = record.get("routing", {})
        counts = routing.get("top1_counts_by_expert", []) if isinstance(routing, dict) else []
        masses = routing.get("routing_mass_by_expert", []) if isinstance(routing, dict) else []
        if len(counts) == len(self._same_training_route_top1_total):
            self._same_training_route_top1_total = [
                a + int(b) for a, b in zip(self._same_training_route_top1_total, counts)
            ]
        if len(masses) == len(self._same_training_route_mass_total):
            self._same_training_route_mass_total = [
                a + float(b) for a, b in zip(self._same_training_route_mass_total, masses)
            ]

    @staticmethod
    def _json_safe(value: Any, depth: int = 0) -> Any:
        if depth > 4:
            return str(value)
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, (list, tuple)):
            return [SameIntegration._json_safe(x, depth + 1) for x in value]
        if isinstance(value, dict):
            return {str(k): SameIntegration._json_safe(v, depth + 1) for k, v in value.items()}
        return str(value)

    def configure_training_logging(self, *, args: Any, state: Any, optimizer: Any = None, lr_scheduler: Any = None) -> None:
        """Initialize the rank-zero training audit files and current step metadata."""
        local_rank = int(getattr(args, "local_rank", -1))
        output_dir = getattr(args, "output_dir", None)
        if not output_dir:
            return
        self._same_training_output_dir = str(output_dir)
        self._same_training_args = args
        os.makedirs(self._same_training_output_dir, exist_ok=True)
        rank_suffix = "" if local_rank in (-1, 0) else f"_rank{local_rank}"
        self._same_training_log_path = os.path.join(
            self._same_training_output_dir, f"training_metrics{rank_suffix}.jsonl"
        )
        config_path = os.path.join(self._same_training_output_dir, "training_config.json")
        if local_rank in (-1, 0) and not os.path.exists(config_path):
            payload = {
                "method": "same",
                "task": int(getattr(self.config, "cur_task", self.cur_task)),
                "training_args": self._json_safe(
                    args.to_dict() if hasattr(args, "to_dict") else vars(args)
                ),
                "same_config": self._json_safe(vars(self.config)),
                "records": {
                    "metrics": "training_metrics.jsonl",
                    "metrics_other_ranks": "training_metrics_rank*.jsonl",
                    "summary": "training_summary.json",
                    "routing": "top1_counts_by_expert and routing_mass_by_expert per optimizer step",
                },
            }
            with open(config_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=True, indent=2)
        self._same_training_optimizer = optimizer
        self._same_training_scheduler = lr_scheduler
        self._same_training_state = state

    def _training_step_record(self, model: Any, loss: Optional[torch.Tensor]) -> Dict[str, Any]:
        state = getattr(self, "_same_training_state", None)
        optimizer = getattr(self, "_same_training_optimizer", None)
        step = int(getattr(state, "global_step", self._same_training_records + 1))
        loss_value: Optional[float] = None
        if isinstance(loss, torch.Tensor) and loss.numel() == 1:
            loss_value = float(loss.detach().float().cpu().item())
        elif isinstance(loss, (int, float)):
            loss_value = float(loss)
        elif state is not None:
            for item in reversed(getattr(state, "log_history", []) or []):
                if isinstance(item, dict) and isinstance(item.get("loss"), (int, float)):
                    loss_value = float(item["loss"])
                    break

        learning_rates: List[float] = []
        if optimizer is not None:
            for group in getattr(optimizer, "param_groups", []) or []:
                try:
                    learning_rates.append(float(group.get("lr", 0.0)))
                except (TypeError, ValueError):
                    pass

        memory: Dict[str, Any] = {}
        if torch.cuda.is_available():
            device = torch.cuda.current_device()
            memory = {
                "device": int(device),
                "allocated": round(torch.cuda.memory_allocated(device) / 2**20, 2),
                "reserved": round(torch.cuda.memory_reserved(device) / 2**20, 2),
                "max_allocated": round(torch.cuda.max_memory_allocated(device) / 2**20, 2),
                "max_reserved": round(torch.cuda.max_memory_reserved(device) / 2**20, 2),
            }

        routing = self._training_routing_delta(model)
        inputs = self._same_diag_inputs
        previous_inputs = getattr(self, "_same_training_prev_inputs", {"batches": 0, "with_images": 0, "input_token_count": 0})
        input_delta = {
            key: int(inputs.get(key, 0)) - int(previous_inputs.get(key, 0))
            for key in ("batches", "with_images", "input_token_count")
        }
        self._same_training_prev_inputs = {
            key: int(inputs.get(key, 0)) for key in ("batches", "with_images", "input_token_count")
        }
        return {
            "timestamp": time.time(),
            "task": int(getattr(self.config, "cur_task", self.cur_task)),
            "optimizer_step": step,
            "epoch": self._json_safe(getattr(state, "epoch", None)),
            "loss": loss_value,
            "learning_rates": learning_rates,
            "gpu_memory_mb": memory,
            "input_delta": input_delta,
            "routing": routing,
        }

    def _training_routing_delta(self, model: Any) -> Dict[str, Any]:
        total_count = 0
        entropy_sum = top1_sum = top2_sum = active_sum = current_mass_sum = 0.0
        switch_count = 0
        top1_total = [0 for _ in range(self.task_num)]
        route_mass_total = [0.0 for _ in range(self.task_num)]
        layer_records: Dict[str, Any] = {}
        for name, module in model.named_modules():
            if not _is_same_linear(module):
                continue
            stats = getattr(module, "_same_diag", {})
            if not isinstance(stats, dict):
                continue
            current = {
                "count": int(stats.get("forward_count", 0)),
                "entropy": float(stats.get("route_entropy_sum", 0.0)),
                "top1": float(stats.get("route_top1_sum", 0.0)),
                "top2": float(stats.get("route_top2_sum", 0.0)),
                "active": float(stats.get("active_experts_sum", 0.0)),
                "current_mass": float(stats.get("current_task_mass_sum", 0.0)),
                "switches": int(stats.get("route_switches", 0)),
                "top1_counts": [int(x) for x in stats.get("top1_counts", [])],
                "route_sum": [
                    float(x)
                    for x in (
                        stats.get("route_sum")
                        if isinstance(stats.get("route_sum"), torch.Tensor)
                        else torch.zeros(self.task_num)
                    ).tolist()
                ],
            }
            previous = self._same_training_prev.get(name, {
                "count": 0, "entropy": 0.0, "top1": 0.0, "top2": 0.0,
                "active": 0.0, "current_mass": 0.0, "switches": 0,
                "top1_counts": [0 for _ in range(self.task_num)],
                "route_sum": [0.0 for _ in range(self.task_num)],
            })
            delta_count = max(0, current["count"] - previous["count"])
            delta_counts = [
                max(0, a - b) for a, b in zip(current["top1_counts"], previous["top1_counts"])
            ]
            delta_mass = [
                max(0.0, a - b) for a, b in zip(current["route_sum"], previous["route_sum"])
            ]
            total_count += delta_count
            entropy_sum += current["entropy"] - previous["entropy"]
            top1_sum += current["top1"] - previous["top1"]
            top2_sum += current["top2"] - previous["top2"]
            active_sum += current["active"] - previous["active"]
            current_mass_sum += current["current_mass"] - previous["current_mass"]
            switch_count += max(0, current["switches"] - previous["switches"])
            top1_total = [a + b for a, b in zip(top1_total, delta_counts)]
            route_mass_total = [a + b for a, b in zip(route_mass_total, delta_mass)]
            if delta_count > 0:
                adapter = getattr(module, "active_adapter", None)
                if isinstance(adapter, (list, tuple)):
                    adapter = adapter[0] if adapter else None
                mask = getattr(module, f"expert_masks_{adapter}", None) if isinstance(adapter, str) else None
                utilization = getattr(module, f"utilization_{adapter}", None) if isinstance(adapter, str) else None
                layer_records[name] = {
                    "forwards": delta_count,
                    "top1_counts_by_expert": delta_counts,
                    "routing_mass_by_expert": [round(x, 6) for x in delta_mass],
                    "route_ema": [
                        round(float(x), 6)
                        for x in (
                            stats.get("route_ema")
                            if isinstance(stats.get("route_ema"), torch.Tensor)
                            else torch.zeros(self.task_num)
                        ).tolist()
                    ],
                    "expert_mask": [
                        round(float(x), 6)
                        for x in (mask.detach().float().cpu() if isinstance(mask, torch.Tensor) else torch.ones(self.task_num)).tolist()
                    ],
                    "utilization_ema": [
                        round(float(x), 6)
                        for x in (utilization.detach().float().cpu() if isinstance(utilization, torch.Tensor) else torch.zeros(self.task_num)).tolist()
                    ],
                }
            self._same_training_prev[name] = current

        denom = max(1, total_count)
        return {
            "forward_count": total_count,
            "route_entropy": entropy_sum / denom,
            "route_top1": top1_sum / denom,
            "route_top2": top2_sum / denom,
            "active_experts": active_sum / denom,
            "current_task_route_mass": current_mass_sum / denom,
            "route_switch_rate": switch_count / max(1, total_count),
            "top1_counts_by_expert": top1_total,
            "routing_mass_by_expert": [round(x / denom, 6) for x in route_mass_total],
            "layers": layer_records,
        }

    def _snapshot_same_carry_buffers(self, model: Any) -> None:
        """Materialize ``cov_*_prev`` / ``cov_prev_valid`` from running cov buffers (call before saving)."""
        for module in model.modules():
            if hasattr(module, "save_task_covariance_snapshot") and hasattr(module, "active_adapter"):
                adapter = getattr(module, "active_adapter", None)
                if isinstance(adapter, (list, tuple)) and adapter:
                    adapter = adapter[0]
                if not isinstance(adapter, str) or not adapter:
                    continue
                module.save_task_covariance_snapshot(adapter)

    def on_task_end(self, model, context: CLContext, task_id: int) -> None:
        self._snapshot_same_carry_buffers(model)
        self.save_training_summary()

    def save_training_summary(self) -> str | None:
        """Persist a compact task-level summary for later experiment review."""
        if self._same_training_output_dir is None:
            return None
        os.makedirs(self._same_training_output_dir, exist_ok=True)
        local_rank = int(getattr(getattr(self, "_same_training_args", None), "local_rank", -1))
        suffix = "" if local_rank in (-1, 0) else f"_rank{local_rank}"
        path = os.path.join(self._same_training_output_dir, f"training_summary{suffix}.json")
        payload = {
            "method": str(getattr(self.config, "method", "same")),
            "task": int(getattr(self.config, "cur_task", self.cur_task)),
            "rank": int(getattr(getattr(self, "_same_training_args", None), "local_rank", -1)),
            "optimizer_steps_logged": int(self._same_training_records),
            "loss_last": self._same_training_loss_last,
            "loss_mean": (
                self._same_training_loss_sum / self._same_training_records
                if self._same_training_records else None
            ),
            "loss_min": self._same_training_loss_min,
            "peak_reserved_gpu_memory_mb": round(self._same_training_peak_reserved_mb, 2),
            "top1_counts_by_expert": self._same_training_route_top1_total,
            "routing_mass_total_by_expert": [
                round(x, 6) for x in self._same_training_route_mass_total
            ],
            "files": {
                "config": "training_config.json",
                "step_metrics": "training_metrics.jsonl",
                "step_metrics_other_ranks": "training_metrics_rank*.jsonl",
                "routing_diagnostics": "same_diagnostics.json",
            },
        }
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=True, indent=2)
        return path

    def get_inference_config(self) -> Dict:
        return {"task_num": self.task_num, "feature_dim": self.feature_dim}

    def _collect_same_runtime_state(self, model: Any) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for name, module in model.named_modules():
            if not _is_same_linear(module):
                continue
            prefix = f"{self._RUNTIME_STATE_PREFIX}{name}."
            out[f"{prefix}current_step"] = torch.tensor(
                int(getattr(module, "current_step", 0)), dtype=torch.int64
            )
            out[f"{prefix}all_frozen"] = torch.tensor(
                bool(getattr(module, "all_frozen", False)), dtype=torch.bool
            )
        return out

    def _restore_same_runtime_state(self, state: Dict[str, Any], model: Any) -> int:
        modules = dict(model.named_modules())
        canonical_modules = {
            self._canonical_router_buffer_key(name): module
            for name, module in modules.items()
        }
        restored = 0
        for key, value in state.items():
            if not isinstance(key, str) or not key.startswith(self._RUNTIME_STATE_PREFIX):
                continue
            tail = key[len(self._RUNTIME_STATE_PREFIX) :]
            if "." not in tail or not isinstance(value, torch.Tensor):
                continue
            module_name, field = tail.rsplit(".", 1)
            module = modules.get(module_name)
            if module is None:
                module = canonical_modules.get(self._canonical_router_buffer_key(module_name))
            if module is None or not _is_same_linear(module):
                continue
            if field == "current_step":
                module.current_step = int(value.item())
                restored += 1
            elif field == "all_frozen":
                module.all_frozen = bool(value.item())
                restored += 1
        return restored

    @staticmethod
    def _layer_diagnostics(module: Any) -> Dict[str, Any]:
        adapter = getattr(module, "active_adapter", None)
        if isinstance(adapter, (list, tuple)):
            adapter = adapter[0] if adapter else None
        stats = getattr(module, "_same_diag", {})
        count = max(1, int(stats.get("forward_count", 0)))
        result: Dict[str, Any] = {
            "forward_count": int(stats.get("forward_count", 0)),
            "route_entropy": float(stats.get("route_entropy_sum", 0.0)) / count,
            "route_top1": float(stats.get("route_top1_sum", 0.0)) / count,
            "route_top2": float(stats.get("route_top2_sum", 0.0)) / count,
            "active_experts": float(stats.get("active_experts_sum", 0.0)) / count,
            "input_energy": float(stats.get("input_energy_sum", 0.0)) / count,
            "current_task_route_mass": float(stats.get("current_task_mass_sum", 0.0)) / count,
            "route_switch_rate": float(stats.get("route_switches", 0)) / max(1, count - 1),
            "expert_mask_active_ratio": None,
            "top1_counts_by_expert": [int(x) for x in stats.get("top1_counts", [])],
            "covariance_spectrum_drift": None,
            "covariance_subspace_overlap": None,
            "route_ema": None,
        }
        if isinstance(stats.get("route_ema"), torch.Tensor):
            result["route_ema"] = [float(x) for x in stats["route_ema"].tolist()]
        if isinstance(adapter, str):
            mask = getattr(module, f"expert_masks_{adapter}", None)
            if isinstance(mask, torch.Tensor):
                result["expert_mask_active_ratio"] = float(mask.detach().float().mean().item())
            current_s = getattr(module, f"cov_S_{adapter}", None)
            previous_s = getattr(module, f"cov_S_prev_{adapter}", None)
            current_u = getattr(module, f"cov_U_{adapter}", None)
            previous_u = getattr(module, f"cov_U_prev_{adapter}", None)
            if isinstance(current_s, torch.Tensor) and isinstance(previous_s, torch.Tensor):
                c = current_s.detach().float()
                p = previous_s.detach().float()
                p_norm = float(torch.linalg.vector_norm(p).item())
                if p_norm > 1e-8:
                    result["covariance_spectrum_drift"] = float(
                        torch.linalg.vector_norm(c - p).item() / p_norm
                    )
            if isinstance(current_u, torch.Tensor) and isinstance(previous_u, torch.Tensor):
                rank = min(current_u.shape[1], previous_u.shape[1])
                if rank > 0:
                    overlap = previous_u[:, :rank].detach().float().T @ current_u[:, :rank].detach().float()
                    result["covariance_subspace_overlap"] = float(
                        overlap.square().sum().item() / max(1, rank)
                    )
        return result

    def diagnostics(self, model: Any) -> Dict[str, Any]:
        layers: Dict[str, Any] = {}
        for name, module in model.named_modules():
            if _is_same_linear(module):
                layers[name] = self._layer_diagnostics(module)
        return {
            "method": str(getattr(self.config, "method", "same")),
            "task": int(getattr(self.config, "cur_task", self.cur_task)),
            "task_num": int(self.task_num),
            "input_format": self._same_diag_inputs,
            "layers": layers,
            "definitions": {
                "route_entropy": "Shannon entropy of expert routing; lower is more concentrated.",
                "route_switch_rate": "Rate of top-expert changes between observed forwards.",
                "covariance_spectrum_drift": "||S_current-S_previous||_2 / ||S_previous||_2.",
                "covariance_subspace_overlap": "Normalized squared overlap of current and previous covariance bases.",
                "input_format": "Counts of multimodal batches, token volume, and image tensor rank.",
            },
        }

    def save_diagnostics(self, output_dir: str, model=None, *, filename: str = "same_diagnostics.json") -> str | None:
        root = model if model is not None else getattr(self, "_model_ref", None)
        if root is None:
            return None
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, filename)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.diagnostics(root), handle, ensure_ascii=True, indent=2)
        return path

    def _collect_same_carry_buffer_state(self, model: Any) -> Dict[str, torch.Tensor]:
        """Collect SAME carry-over buffers (CLModel-safe; includes 8-bit SAMELinear layers)."""
        buffer_markers = self.carry_buffer_markers()
        out: Dict[str, torch.Tensor] = {}
        for name, buf in model.named_buffers():
            if any(m in name for m in buffer_markers):
                out[name] = buf.detach().cpu().clone()
        return out

    def save_extra_state(self, output_dir: str, model=None) -> bool:
        os.makedirs(output_dir, exist_ok=True)
        same_state: Dict[str, Any] = dict(self.load_state())

        root = model if model is not None else self._model_ref
        if root is None:
            raise RuntimeError("SameIntegration.save_extra_state: both model and _model_ref are None")

        # Saving must not change optimization state. Snapshot the current task
        # only for the final task directory, never for checkpoint-* folders.
        is_periodic_checkpoint = os.path.basename(os.path.normpath(output_dir)).startswith(
            "checkpoint-"
        )
        if not is_periodic_checkpoint:
            self._snapshot_same_carry_buffers(root)

        carry_buffers = self._collect_same_carry_buffer_state(root)
        same_state.update(carry_buffers)
        same_state.update(self._collect_same_runtime_state(root))
        n_carry = len(carry_buffers)

        if n_carry == 0 and not same_state:
            raise RuntimeError(
                "SameIntegration.save_extra_state: no SAME carry-over buffers "
                "(cov_*/importance/cov_prev_valid) found on model; refusing empty save."
            )

        if not same_state:
            return False

        extra = self._same_state_to_tensor_bundle(same_state)
        self.merge_extra_into_adapter_safetensors(
            output_dir, extra, on_duplicate_key="prefer_second"
        )
        torch.save(same_state, os.path.join(output_dir, "same_state.bin"))
        self.save_diagnostics(output_dir, root)
        return True

    def load_extra_state(self, load_dir: str, model=None) -> bool:
        state_from_bin, state_from_st, bin_path, st_path = self._read_router_checkpoint_files(
            load_dir, carryover_bin="same_state.bin"
        )
        state, p = self._merge_router_checkpoint_states(
            state_from_bin,
            state_from_st,
            bin_path=bin_path,
            st_path=st_path,
        )
        if not state:
            return False

        target = getattr(model, "_base_model", None) or model if model is not None else None

        copied = 0
        missing = 0
        tracked_buffers: List[str] = []
        state_keys = [k for k in state.keys() if isinstance(k, str)]
        same_task_resume = self._is_same_task_checkpoint(load_dir)
        buffer_markers = (
            self.carry_buffer_markers()
            if same_task_resume
            else self._CROSS_TASK_BUFFER_MARKERS
        )
        tensor_index = self._build_router_tensor_index(state, buffer_markers)

        self.restore_state(state, model=model)

        if target is not None:
            for buf_name, buf in target.named_buffers():
                if not any(m in buf_name for m in buffer_markers):
                    continue

                tracked_buffers.append(buf_name)

                if buf_name in state and isinstance(state[buf_name], torch.Tensor):
                    buf.data.copy_(state[buf_name].to(dtype=buf.dtype, device=buf.device))
                    copied += 1
                    continue

                ck = self._canonical_router_buffer_key(buf_name)
                src = tensor_index.get(ck)
                if src is not None:
                    buf.data.copy_(src.to(dtype=buf.dtype, device=buf.device))
                    copied += 1
                    continue

                cands = [k for k in state_keys if k.endswith(buf_name) or buf_name.endswith(k)]
                if not cands:
                    missing += 1
                    continue
                best = max(cands, key=len)
                if isinstance(state[best], torch.Tensor):
                    buf.data.copy_(state[best].to(dtype=buf.dtype, device=buf.device))
                    copied += 1

        if model is not None:
            if same_task_resume:
                self._restore_same_runtime_state(state, model)
            self.sync_same_cur_task(model)
            self._reconcile_cov_prev_valid_buffers(model)

        cov_valid: List[bool] = []
        if target is not None:
            for buf_name, buf in target.named_buffers():
                if "cov_prev_valid_" in buf_name:
                    try:
                        cov_valid.append(bool(buf.detach().cpu().item()))
                    except Exception:
                        pass

        if tracked_buffers and copied == 0:
            raise RuntimeError(
                f"SAME load_extra_state: checkpoint under {load_dir} has no matching buffer tensors "
                f"for {len(tracked_buffers)} tracked SAME buffers (key mismatch or empty save)."
            )

        if copied > 0 and cov_valid and sum(cov_valid) == 0 and self.cur_task > 0:
            raise RuntimeError(
                f"SAME extra state loaded from {p} but cov_prev_valid remains all False. "
                f"copied={copied}, missing={missing}, tracked={len(tracked_buffers)}"
            )

        return copied > 0 

