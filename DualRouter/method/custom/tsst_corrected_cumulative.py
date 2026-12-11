"""Cumulative module packages whose all-on endpoint is retained TSST.

The original TSST implementation is unchanged. Prefixes remove operations
according to the v30 module contract, rather than using the old transplant.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import MethodType

import torch

from method.custom.moelora.integration import MoeloraIntegration
from method.custom.same.integration import SameIntegration
from method.custom.tsst_v2.integration import Tsst_v2Integration, _is_tsst_v2_linear
from method.custom.tsst_v2_retained.integration import (
    TsstV2RetainedIntegration, expert_parameters,
)
from PEFT.tuners.custom.tsst_v2 import _TSSTV2RoutingMixin

VERSION = "tsst_corrected_cumulative_v1"
MARKER = "tsst_corrected_cumulative.json"


def definition(stage):
    return {
        "version": VERSION, "stage": stage,
        "modules": [f"M{i}" for i in range(1, stage + 1)],
        "full_runtime_identity": "tsst_v2_retained",
        "router_gradient_conditioning": stage >= 1,
        "affinity_memory_retrieval": stage >= 1,
        "compatibility_fusion": stage >= 2,
        "prototype_prior_and_top2": stage >= 2,
        "activation_mask_application": stage >= 2,
        "expert_gradient_conditioning": stage >= 3,
        "running_importance_and_mask_refresh": stage >= 3,
        "selective_effective_commit_and_reset": stage >= 3,
        "historical_expert_retention": stage >= 3,
        "prefix_memory_write": "fifo_raw_snapshot_carry" if 0 < stage < 3 else None,
    }


def check_marker(directory, stage):
    value = json.loads((Path(directory) / MARKER).read_text(encoding="utf-8"))
    if value.get("definition") != definition(stage):
        raise RuntimeError(f"Corrected cumulative definition mismatch: {directory}")
    return value


def write_marker(directory, stage, task):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    (path / MARKER).write_text(json.dumps({
        "definition": definition(stage), "task": int(task),
    }, indent=2) + "\n", encoding="utf-8")


def _identity_mask(layer, probabilities):
    return probabilities


def _identity_topk(layer, probabilities, prior, k=2):
    return probabilities


def _no_statistics(layer, *args, **kwargs):
    return None


def _unscaled_retrieval(layer, sample, adapter):
    retrieved = _TSSTV2RoutingMixin._tsst_v2_retrieval(layer, sample, adapter)
    if retrieved is None:
        return None
    _, prior, _, weights = retrieved
    values = getattr(layer, f"tsst_v2_memory_router_{adapter}").float()
    return torch.einsum("c,ced->ed", weights, values), prior, weights.new_ones(()), weights


@torch.no_grad()
def fifo_raw_snapshot(layer, adapter, task):
    """Minimal memory write for M1 without M3's effective commit/reset policy."""
    last = getattr(layer, f"tsst_v2_last_consolidated_task_{adapter}")
    if int(last.item()) == int(task):
        return False
    count = int(getattr(layer, f"tsst_v2_task_feature_count_{adapter}").item())
    if count <= 0:
        raise RuntimeError("No activation observations at cumulative boundary")
    valid = getattr(layer, f"tsst_v2_memory_valid_{adapter}")
    ids = getattr(layer, f"tsst_v2_memory_task_id_{adapter}")
    empty = torch.nonzero(~valid, as_tuple=False).flatten()
    index = int(empty[0].item()) if empty.numel() else int(torch.argmin(ids).item())
    q = layer.tsst_v2_key_rank
    prior = getattr(layer, f"importance_{adapter}").detach().float().clamp_min(0)
    values = {
        "U": getattr(layer, f"cov_U_{adapter}")[:, :q],
        "S": getattr(layer, f"cov_S_{adapter}")[:q],
        "mean": getattr(layer, f"tsst_v2_task_feature_sum_{adapter}").float() / count,
        "router": layer.lora_router[adapter].weight.detach(),
        "prior": prior / prior.sum().clamp_min(1e-8),
    }
    for name, value in values.items():
        target = getattr(layer, f"tsst_v2_memory_{name}_{adapter}")
        target[index].copy_(value.to(target))
    valid[index] = True
    ids[index] = int(task)
    getattr(layer, f"tsst_v2_memory_usage_{adapter}")[index] = 1
    for name in ("feature_sum", "feature_count", "retrieval_sum", "residual_coeff_sum", "retrieval_count"):
        getattr(layer, f"tsst_v2_task_{name}_{adapter}").zero_()
    last.fill_(int(task))
    return True


def bind_prefix(layer, stage):
    if stage == 3:
        return  # All-on execution uses the original layer without patching.
    if stage not in (1, 2):
        raise ValueError(stage)
    adapter = layer.active_adapter
    # These are the expert hooks installed by this layer's constructor, before
    # DDP/DeepSpeed attaches any gradient hooks. Keep M1's router hook intact.
    if not getattr(layer, "_corrected_prefix_bound", False):
        for expert in layer.lora_A[adapter].loraA:
            hooks = expert.mlp.weight._backward_hooks
            if hooks is not None:
                hooks.clear()
        layer._update_activation_metrics = MethodType(_no_statistics, layer)
        layer._apply_adaptive_freezing = MethodType(_no_statistics, layer)
        if stage == 1:
            layer._tsst_v2_retrieval = MethodType(_unscaled_retrieval, layer)
            layer.tsst_v2_gate_max = 0.0
            layer.tsst_v2_prior_strength = 0.0
            layer._get_masked_routing = MethodType(_identity_mask, layer)
            layer._apply_topk_sparsification = MethodType(_identity_topk, layer)
        layer._corrected_prefix_bound = True
        layer._corrected_stage = stage
    elif layer._corrected_stage != stage:
        raise RuntimeError("Attempted to change a live cumulative stage")
    for _, _, parameter in expert_parameters(layer):
        parameter.requires_grad_(True)
    for parameter in layer.lora_router.parameters():
        parameter.requires_grad_(True)


class CorrectedCumulativeIntegration(TsstV2RetainedIntegration):
    STAGE = None

    def __init__(self, config):
        if self.STAGE not in (1, 2, 3):
            raise ValueError("Select an explicit cumulative stage")
        super().__init__(config)
        if self.STAGE == 1:
            # Persist the disabled fusion terms in adapter_config as well as
            # the stage marker, rather than relying on an in-memory patch.
            self.gate_max = 0.0
            self.prior_strength = 0.0

    def _apply_retention(self, model):
        if self.STAGE == 3:
            return super()._apply_retention(model)
        layers = [m for m in model.modules() if _is_tsst_v2_linear(m)]
        if not layers:
            raise RuntimeError("Corrected cumulative model has no TSST layers")
        for layer in layers:
            bind_prefix(layer, self.STAGE)

    def on_input_prep(self, model, args, kwargs, context):
        if self.STAGE >= 2:
            return super().on_input_prep(model, args, kwargs, context)

    def pre_generate_hook(self, model, input_ids, images, context):
        if self.STAGE >= 2:
            return super().pre_generate_hook(model, input_ids, images, context)
        return True

    def configure_training_logging(self, *, args, state, optimizer=None, lr_scheduler=None):
        parent = TsstV2RetainedIntegration if self.STAGE == 3 else Tsst_v2Integration
        return parent.configure_training_logging(self, args=args, state=state,
            optimizer=optimizer, lr_scheduler=lr_scheduler)

    def on_step_end(self, model, context, loss=None):
        parent = TsstV2RetainedIntegration if self.STAGE == 3 else SameIntegration
        return parent.on_step_end(self, model, context, loss=loss)

    def diagnostics(self, model):
        parent = TsstV2RetainedIntegration if self.STAGE == 3 else Tsst_v2Integration
        result = parent.diagnostics(self, model)
        result["cumulative_definition"] = definition(self.STAGE)
        return result

    def on_task_end(self, model, context, task_id):
        if self.STAGE == 3:
            return super().on_task_end(model, context, task_id)
        SameIntegration.on_task_end(self, model, context, task_id)
        # As in retained TSST, each rank commits its observed activation state
        # and the rank-zero checkpoint supplies the next task's starting state.
        count = 0
        for layer in model.modules():
            if _is_tsst_v2_linear(layer):
                count += int(fifo_raw_snapshot(layer, layer.active_adapter, task_id))
        if count == 0:
            raise RuntimeError("No corrected cumulative boundary was committed")

    def save_extra_state(self, output_dir, model=None):
        parent = TsstV2RetainedIntegration if self.STAGE == 3 else Tsst_v2Integration
        saved = parent.save_extra_state(self, output_dir, model=model)
        write_marker(output_dir, self.STAGE, self.cur_task)
        return saved

    def load_extra_state(self, load_dir, model=None):
        check_marker(load_dir, self.STAGE)
        parent = TsstV2RetainedIntegration if self.STAGE == 3 else Tsst_v2Integration
        saved = parent.load_extra_state(self, load_dir, model=model)
        self._apply_retention(model if model is not None else self._model_ref)
        return saved


class CorrectedBaseIntegration(MoeloraIntegration):
    def save_extra_state(self, output_dir, model=None):
        write_marker(output_dir, 0, self.cur_task)
        return True

    def load_extra_state(self, load_dir, model=None):
        check_marker(load_dir, 0)
        return True
