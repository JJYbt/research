"""Keep historical expert functions within TSST's task-boundary lifecycle.

This additive experiment profile uses the existing v2 forward architecture.
It changes expert trainability, never evaluation-time expert selection.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import MethodType

import torch

from method.custom.tsst_v2.integration import Tsst_v2Integration, _is_tsst_v2_linear
from method.factory import CLMethodFactory


POLICY = "freeze_historical_ab_v1"


def expert_parameters(layer):
    """Yield both LoRA factors with stable per-layer expert identities."""
    for adapter in layer.lora_A:
        a = layer.lora_A[adapter].loraA
        b = layer.lora_B[adapter].loraB
        if len(a) != len(b) or len(a) != layer.expert_num:
            raise RuntimeError("Expert A/B bank sizes disagree")
        for expert in range(layer.expert_num):
            for factor, module in (("A", a[expert]), ("B", b[expert])):
                for name, parameter in module.named_parameters():
                    yield f"{adapter}.{expert}.{factor}.{name}", expert, parameter


def apply_layer_policy(layer):
    task = int(layer.cur_task)
    if not 0 <= task < layer.expert_num:
        raise ValueError(f"Invalid current expert {task}/{layer.expert_num}")
    for _, expert, parameter in expert_parameters(layer):
        parameter.requires_grad_(expert == task)
        if expert != task:
            # A stale gradient must not allow an existing optimizer to update it.
            parameter.grad = None
    for parameter in layer.lora_router.parameters():
        parameter.requires_grad_(True)


def _retained_reset(layer, adapter):
    layer._retention_original_reset(adapter)
    apply_layer_policy(layer)


def bind_layer_policy(layer):
    # Pretrained models are often in eval mode when PEFT layers are injected.
    # The layer's construction-time training_signal is not the later Trainer
    # mode, so it cannot be used to decide whether retention is required.
    if not hasattr(layer, "_retention_original_reset"):
        layer._retention_original_reset = layer.reset_for_new_task
        layer.reset_for_new_task = MethodType(_retained_reset, layer)
    apply_layer_policy(layer)


def assert_layer_policy(layer):
    task = int(layer.cur_task)
    for key, expert, parameter in expert_parameters(layer):
        if parameter.requires_grad != (expert == task):
            raise RuntimeError(f"Expert trainability changed unexpectedly: {key}")
    if not all(p.requires_grad for p in layer.lora_router.parameters()):
        raise RuntimeError("The residual router must remain trainable")


def retained_fingerprints(model):
    """Task-boundary invariant; no full parameter copies are retained in RAM."""
    result = {}
    for name, layer in model.named_modules():
        if not _is_tsst_v2_linear(layer):
            continue
        for key, expert, parameter in expert_parameters(layer):
            if expert == int(layer.cur_task):
                continue
            value = parameter.detach().cpu().contiguous()
            raw = value.view(torch.uint8).numpy().tobytes()
            result[f"{name}.{key}"] = hashlib.sha256(raw).hexdigest()
    return result


@CLMethodFactory.register("tsst_v2_retained")
class TsstV2RetainedIntegration(Tsst_v2Integration):
    """An isolated run profile, not a separate publication contribution."""

    def __init__(self, config):
        super().__init__(config)
        self._retention_before = None
        self._retention_output = None
        self._retention_audit = {"policy": POLICY, "status": "not_started"}

    def _apply_retention(self, model):
        layers = [m for m in model.modules() if _is_tsst_v2_linear(m)]
        if not layers:
            raise RuntimeError("No TSST v2 layers found for expert retention")
        for layer in layers:
            bind_layer_policy(layer)
            assert_layer_policy(layer)

    def initialize_model(self, model):
        super().initialize_model(model)
        self._apply_retention(model)

    def load_extra_state(self, load_dir, model=None):
        marker = Path(load_dir) / "expert_retention_policy.json"
        if not marker.exists() or json.loads(marker.read_text())["policy"] != POLICY:
            raise RuntimeError(
                "Protected training/inference requires a retained-profile checkpoint; "
                "start its sequence at Task0 in a new output directory."
            )
        loaded = super().load_extra_state(load_dir, model=model)
        if not loaded:
            raise RuntimeError("Retained checkpoint is missing its v2 carry state")
        root = model if model is not None else getattr(self, "_model_ref", None)
        if root is None:
            raise RuntimeError("Model missing after loading retained state")
        self._apply_retention(root)
        return loaded

    def prepare_training_data(self, data_args, model_args, training_args=None):
        super().prepare_training_data(data_args, model_args, training_args)
        # The loader has completed checkpoint loading before this hook. This
        # establishes the final flags before Trainer builds optimizer groups.
        root = getattr(self, "_model_ref", None)
        if root is None:
            raise RuntimeError("Model missing before optimizer construction")
        self._apply_retention(root)

    def _write_audit(self):
        if self._retention_output is not None:
            self._retention_output.parent.mkdir(parents=True, exist_ok=True)
            self._retention_output.write_text(
                json.dumps(self._retention_audit, indent=2) + "\n", encoding="utf-8"
            )

    def configure_training_logging(self, *, args, state, optimizer=None, lr_scheduler=None):
        super().configure_training_logging(
            args=args, state=state, optimizer=optimizer, lr_scheduler=lr_scheduler
        )
        root = getattr(self, "_model_ref", None)
        if root is None:
            raise RuntimeError("Model missing at training start")
        for layer in root.modules():
            if _is_tsst_v2_linear(layer):
                assert_layer_policy(layer)
        if self._retention_before is None:
            self._retention_before = retained_fingerprints(root)
            rank = int(getattr(args, "process_index", 0))
            self._retention_output = Path(args.output_dir) / f"expert_retention_audit_rank{rank}.json"
            self._retention_audit.update(
                status="training", task=int(self.cur_task),
                retained_tensors=len(self._retention_before),
                start_global_step=int(state.global_step),
            )
            self._write_audit()

    def on_step_end(self, model, context, loss=None):
        for layer in model.modules():
            if _is_tsst_v2_linear(layer):
                assert_layer_policy(layer)
        return super().on_step_end(model, context, loss)

    def on_task_end(self, model, context, task_id):
        if self._retention_before is None:
            raise RuntimeError("Retention audit was not initialized before training")
        super().on_task_end(model, context, task_id)
        after = retained_fingerprints(model)
        changed = sorted(
            key for key in self._retention_before.keys() | after.keys()
            if self._retention_before.get(key) != after.get(key)
        )
        self._retention_audit.update(
            status="failed" if changed else "passed", changed_tensors=changed,
            retained_tensors_unchanged=not changed,
        )
        self._write_audit()
        if changed:
            raise RuntimeError(f"Retained expert parameters changed: {changed[:4]}")

    def diagnostics(self, model):
        result = super().diagnostics(model)
        result["architecture"]["expert_retention_policy"] = POLICY
        result["expert_retention_audit"] = dict(self._retention_audit)
        return result

    def save_extra_state(self, output_dir, model=None):
        saved = super().save_extra_state(output_dir, model=model)
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        (Path(output_dir) / "expert_retention_policy.json").write_text(
            json.dumps({"policy": POLICY, "task": int(self.cur_task)}, indent=2) + "\n",
            encoding="utf-8",
        )
        return saved


# core.load_model resolves method classes with method_name.capitalize().
Tsst_v2_retainedIntegration = TsstV2RetainedIntegration
