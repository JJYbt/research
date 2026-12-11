"""Cumulative TSST modules on one unchanged MoELoRA expert/operator backbone.

Stages: 1 memory/retrieval + plain fusion and FIFO snapshots; 2 compatibility
fusion; 3 selective effective-state transfer, residual reset and expert retention.
SAME gradient preconditioning, adaptive masks and CLIP prototype routing are absent
from every column, including the complete three-module column.
"""
import hashlib
import json
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F

from method.custom.moelora.integration import MoeloraIntegration
from PEFT.tuners.custom.moelora import MoELoRALinear
from PEFT.tuners.custom.tsst_v2 import _TSSTV2RoutingMixin, _V2_KWARG_DEFAULTS
from PEFT.tuners.custom.same import SAMELinear, _same_inside_activation_checkpoint_recompute

VERSION = 'moelora_cumulative_v1'


def _layers(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, MoELoRALinear)]


def _expert_params(layer):
    for adapter in layer.lora_A:
        for factor, modules in [('A', layer.lora_A[adapter].loraA), ('B', layer.lora_B[adapter].loraB)]:
            for expert, module in enumerate(modules):
                for name, parameter in module.named_parameters():
                    yield f'{adapter}.{expert}.{factor}.{name}', expert, parameter


def _apply_policy(layer):
    for _, expert, parameter in _expert_params(layer):
        trainable = layer.cumulative_stage < 3 or expert == layer.cur_task
        parameter.requires_grad_(trainable)
        if not trainable:
            parameter.grad = None
    for parameter in layer.lora_router.parameters():
        parameter.requires_grad_(True)


@torch.no_grad()
def _plain_retrieval(layer, sample, adapter):
    value = _TSSTV2RoutingMixin._tsst_v2_retrieval(layer, sample, adapter)
    if value is None:
        return None
    _, prior, _, slots = value
    router = getattr(layer, f'tsst_v2_memory_router_{adapter}').float()
    return torch.einsum('c,ced->ed', slots, router), prior, slots.new_ones(()), slots


def cumulative_forward(layer, x, **kwargs):
    adapter = layer.active_adapter
    if adapter not in layer.lora_A or layer.disable_adapters or layer.r[adapter] <= 0 or layer.merged:
        return layer._cumulative_original_forward(x, **kwargs)
    previous_dtype = x.dtype
    result = F.linear(x, layer.weight.T if layer.fan_in_fan_out else layer.weight, bias=layer.bias)
    dropped = layer.lora_dropout[adapter](x)
    router = layer.lora_router[adapter]
    flat = dropped.reshape(-1, dropped.size(-1)).to(dtype=router.weight.dtype)
    probabilities = F.softmax(router(flat), dim=-1)
    recompute = _same_inside_activation_checkpoint_recompute()
    if layer.training and not recompute:
        # The key sketch has a separate deterministic random stream. Adding
        # statistics must not perturb baseline dropout or sampler RNG states.
        devices = [flat.device.index] if flat.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(42000 + layer.layer_id * 101 + layer.current_step)
            SAMELinear._update_router_covariance(layer, flat.detach(), adapter)
    route, _ = layer._tsst_mix_routing(probabilities.mean(0), flat, adapter, base_temperature=1.0)
    has_memory = bool(getattr(layer, f'tsst_v2_memory_valid_{adapter}').any().item())
    # An empty memory preserves MoELoRA's per-token route exactly. Once memory
    # exists, the TSST routing module provides its shared historical route.
    g = route.reshape(*([1] * (dropped.ndim - 1)), -1) if has_memory else probabilities.reshape(*dropped.shape[:-1], -1)
    g = g.to(dtype=dropped.dtype)
    a = layer.lora_A[adapter].loraA
    b = layer.lora_B[adapter].loraB
    middle = a[0](dropped) * g[..., 0:1]
    for expert in range(1, layer.expert_num):
        middle = middle + a[expert](dropped) * g[..., expert:expert + 1]
    update = b[0](middle) * g[..., 0:1]
    for expert in range(1, layer.expert_num):
        update = update + b[expert](middle) * g[..., expert:expert + 1]
    if layer.training and not recompute:
        with torch.no_grad():
            metrics = route.unsqueeze(0).expand(flat.size(0), -1) if has_memory else probabilities.detach()
            SAMELinear._update_activation_metrics(layer, metrics, flat.detach())
        layer.current_step += 1
    return (result + update * layer.scaling[adapter]).to(previous_dtype)


def attach_layer(layer, stage, config, task):
    if stage not in (1, 2, 3):
        raise ValueError(stage)
    layer.cumulative_stage, layer.cur_task = stage, int(task)
    if not hasattr(layer, '_cumulative_original_forward'):
        layer._cumulative_original_forward = layer.forward
        layer.current_step = 0
        layer.max_components = 64
        layer._same_diag = {}
        # Reuse only TSST memory operations and read-only feature statistics,
        # without constructing SAME layers or registering their gradient hooks.
        for name, value in _TSSTV2RoutingMixin.__dict__.items():
            if name.startswith('__'):
                continue
            if isinstance(value, staticmethod):
                setattr(layer, name, value.__func__)
            elif callable(value):
                setattr(layer, name, MethodType(value, layer))
        for adapter in layer.lora_router:
            weight = layer.lora_router[adapter].weight
            d, k = layer.in_features, min(64, layer.in_features)
            layer.register_buffer(f'cov_U_{adapter}', weight.new_zeros(d, k))
            layer.register_buffer(f'cov_S_{adapter}', weight.new_zeros(k))
            layer.register_buffer(f'cov_alpha_{adapter}', weight.new_zeros(()))
            layer.register_buffer(f'utilization_{adapter}', weight.new_full((layer.expert_num,), 1.0 / layer.expert_num))
            layer.register_buffer(f'importance_{adapter}', weight.new_full((layer.expert_num,), 1.0 / layer.expert_num))
            values = {n: getattr(config, n, v) for n, v in _V2_KWARG_DEFAULTS.items()}
            if stage == 1:
                values.update(tsst_v2_gate_max=0.0, tsst_v2_prior_strength=0.0)
            layer._init_tsst_v2_state(adapter, values)
        layer.forward = MethodType(cumulative_forward, layer)
    if stage == 1:
        layer._tsst_v2_retrieval = MethodType(_plain_retrieval, layer)
    _apply_policy(layer)


@torch.no_grad()
def _fifo_raw_snapshot(layer, adapter, task):
    last = getattr(layer, f'tsst_v2_last_consolidated_task_{adapter}')
    if int(last.item()) == task:
        return False
    n = int(getattr(layer, f'tsst_v2_task_feature_count_{adapter}').item())
    if n <= 0:
        raise RuntimeError('No observed features at task boundary')
    valid = getattr(layer, f'tsst_v2_memory_valid_{adapter}')
    ids = getattr(layer, f'tsst_v2_memory_task_id_{adapter}')
    empty = torch.nonzero(~valid, as_tuple=False).flatten()
    index = int(empty[0].item()) if empty.numel() else int(torch.argmin(ids).item())
    q = layer.tsst_v2_key_rank
    prior = getattr(layer, f'importance_{adapter}').detach().float().clamp_min(0.0)
    values = {'U': getattr(layer, f'cov_U_{adapter}')[:, :q],
              'S': getattr(layer, f'cov_S_{adapter}')[:q],
              'mean': getattr(layer, f'tsst_v2_task_feature_sum_{adapter}').float() / n,
              'router': layer.lora_router[adapter].weight.detach(),
              'prior': prior / prior.sum().clamp_min(1e-8)}
    for name, value in values.items():
        target = getattr(layer, f'tsst_v2_memory_{name}_{adapter}')
        target[index].copy_(value.to(target))
    valid[index], ids[index] = True, task
    getattr(layer, f'tsst_v2_memory_usage_{adapter}')[index] = 1.0
    for name in ['feature_sum', 'feature_count', 'retrieval_sum', 'residual_coeff_sum', 'retrieval_count']:
        getattr(layer, f'tsst_v2_task_{name}_{adapter}').zero_()
    last.fill_(task)
    # Prefixes deliberately carry the ordinary MoELoRA router into the next
    # task. Effective-state consolidation and reset belong to module three.
    return True


class TSSTMoELoRACumulativeIntegration(MoeloraIntegration):
    stage = None

    def __init__(self, config):
        super().__init__(config)
        if self.stage not in (1, 2, 3):
            raise ValueError('A cumulative stage is required')
        self._model_ref = None
        self._retained_before, self._audit_path = None, None

    def _bind(self, model):
        layers = _layers(model)
        if len(layers) != 96:
            raise RuntimeError(f'Expected all 96 FFN projections, found {len(layers)}')
        for _, layer in layers:
            attach_layer(layer, self.stage, self.config, self.cur_task)

    def initialize_model(self, model):
        super().initialize_model(model)
        self._model_ref = model
        self._bind(model)

    def prepare_training_data(self, data_args, model_args, training_args=None):
        self._bind(self._model_ref)

    def _fingerprints(self, model):
        result = {}
        for name, layer in _layers(model):
            for key, expert, parameter in _expert_params(layer):
                if expert != self.cur_task:
                    raw = parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
                    result[f'{name}.{key}'] = hashlib.sha256(raw).hexdigest()
        return result

    def configure_training_logging(self, *, args, state, optimizer=None, lr_scheduler=None):
        if self.stage == 3 and self._retained_before is None:
            self._retained_before = self._fingerprints(self._model_ref)
            self._audit_path = Path(args.output_dir) / f'expert_retention_audit_rank{int(args.process_index)}.json'
            self._audit_path.parent.mkdir(parents=True, exist_ok=True)
            self._audit_path.write_text(json.dumps({'status': 'training', 'task': self.cur_task,
                                                   'policy': 'freeze_historical_ab_v1'}, indent=2) + '\n')

    def on_task_end(self, model, context, task_id):
        for _, layer in _layers(model):
            adapter = layer.active_adapter
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                # Task-level means and effective-router coefficients include
                # every rank's training calls. The most recent rank-0 key
                # sketch is committed, then the complete state is broadcast.
                for name in ['feature_sum', 'feature_count', 'retrieval_sum', 'residual_coeff_sum', 'retrieval_count']:
                    torch.distributed.all_reduce(getattr(layer, f'tsst_v2_task_{name}_{adapter}'))
                importance = getattr(layer, f'importance_{adapter}')
                torch.distributed.all_reduce(importance)
                importance.div_(torch.distributed.get_world_size())
            if self.stage == 3:
                layer.consolidate_tsst_v2_state(adapter, int(task_id))
            else:
                _fifo_raw_snapshot(layer, adapter, int(task_id))
            # Share the committed state so the next task starts from one memory.
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                for _, buffer in layer.named_buffers():
                    # SVD covariance bases may have column-major strides.
                    # NCCL requires contiguous storage; copy received values
                    # back into the registered buffer without changing layout.
                    contiguous = buffer.contiguous()
                    torch.distributed.broadcast(contiguous, src=0)
                    if not buffer.is_contiguous():
                        buffer.copy_(contiguous)
        if self.stage == 3:
            if self._retained_before is None:
                raise RuntimeError('Retention audit did not start before training')
            after = self._fingerprints(model)
            changed = [k for k in self._retained_before.keys() | after.keys()
                       if self._retained_before.get(k) != after.get(k)]
            self._audit_path.write_text(json.dumps({'status': 'failed' if changed else 'passed',
                'task': int(task_id), 'policy': 'freeze_historical_ab_v1',
                'retained_tensors_unchanged': not changed, 'changed_tensors': changed}, indent=2) + '\n')
            if changed:
                raise RuntimeError('Historical expert factors changed')

    def save_extra_state(self, output_dir, model=None):
        model = model if model is not None else self._model_ref
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        payload = {}
        for name, layer in _layers(model):
            for key, buffer in layer.named_buffers():
                if key.startswith(('tsst_v2_', 'cov_', 'importance_', 'utilization_')):
                    payload[f'{name}::{key}'] = buffer.detach().cpu()
            payload[f'{name}::__current_step__'] = torch.tensor(layer.current_step)
        torch.save(payload, path / 'tsst_cumulative_state.bin')
        (path / 'tsst_cumulative.json').write_text(json.dumps({
            'version': VERSION, 'stage': self.stage, 'task': self.cur_task,
            'baseline': 'MoELoRA', 'same_gradient_hooks': False, 'same_adaptive_mask': False,
            'clip_prototype_routing': False, 'expert_retention': self.stage == 3,
            'memory_write': 'selective_effective_reset' if self.stage == 3 else 'fifo_raw_carry',
        }, indent=2) + '\n', encoding='utf-8')
        return True

    def load_extra_state(self, load_dir, model=None):
        model = model if model is not None else self._model_ref
        path = Path(load_dir)
        marker = json.loads((path / 'tsst_cumulative.json').read_text())
        if marker['version'] != VERSION or marker['stage'] != self.stage:
            raise RuntimeError('Cumulative experiment checkpoint identity mismatch')
        self._bind(model)
        payload = torch.load(path / 'tsst_cumulative_state.bin', map_location='cpu', weights_only=True)
        same_task = path.name.startswith('checkpoint-')
        expected = set()
        for name, layer in _layers(model):
            for key, buffer in layer.named_buffers():
                if key.startswith(('tsst_v2_', 'cov_', 'importance_', 'utilization_')):
                    ident = f'{name}::{key}'
                    expected.add(ident)
                    buffer.copy_(payload[ident].to(buffer))
            ident = f'{name}::__current_step__'
            expected.add(ident)
            layer.current_step = int(payload[ident].item()) if same_task else 0
            if not same_task:
                for adapter in layer.lora_router:
                    getattr(layer, f'cov_alpha_{adapter}').zero_()
            _apply_policy(layer)
        if expected != set(payload):
            raise RuntimeError('Cumulative checkpoint buffer coverage mismatch')
        return True
