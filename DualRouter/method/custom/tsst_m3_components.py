"""Isolated, one-factor M3 controls of the retained TSST implementation."""
from pathlib import Path
from types import MethodType
import json
import torch
from method.custom.same.integration import SameIntegration
from method.custom.tsst_v2.integration import Tsst_v2Integration, _is_tsst_v2_linear
from method.custom.tsst_v2_retained.integration import (
    TsstV2RetainedIntegration, retained_fingerprints, expert_parameters, assert_layer_policy,
)

MARKER='m3_component_protocol.json'
METHODS=('tsst_m3_matched_full','tsst_m3_no_commit','tsst_m3_fifo','tsst_m3_no_retention')
VARIANTS=('full','no_commit','fifo','no_retention')

def definition(variant):
    if variant not in VARIANTS:raise ValueError(variant)
    return {'version':1,'variant':variant,'reference':'tsst_v2_retained',
        'effective_commit_and_reset':variant!='no_commit',
        'memory_policy':'fifo' if variant=='fifo' else 'joint_key_router_usage_novelty',
        'historical_experts_frozen':variant!='no_retention',
        'future_experts_frozen':True,'expert_gradient_conditioning':True,
        'importance_and_mask_statistics':True,'retrieval_and_fusion':'unchanged_full',
        'memory_capacity':4,'inference_router_temperature':1}

def check_marker(folder,variant):
    value=json.loads((Path(folder)/MARKER).read_text())
    if value['definition']!=definition(variant):raise RuntimeError('M3 variant mismatch: '+str(folder))
    return value

def apply_unretained(layer):
    task=int(layer.cur_task)
    for _,expert,param in expert_parameters(layer):
        param.requires_grad_(expert<=task)
        if expert>task:param.grad=None
    for param in layer.lora_router.parameters():param.requires_grad_(True)

def unretained_reset(layer,adapter):
    layer._m3_original_reset(adapter);apply_unretained(layer)

def choose_slot(layer,adapter):
    if layer._m3_variant=='fifo':
        valid=getattr(layer,f'tsst_v2_memory_valid_{adapter}')
        free=torch.nonzero(~valid,as_tuple=False).flatten()
        index=int(free[0]) if free.numel() else int(torch.argmin(getattr(layer,f'tsst_v2_memory_task_id_{adapter}')))
    else:index=layer._m3_original_choose(adapter)
    valid=getattr(layer,f'tsst_v2_memory_valid_{adapter}')
    layer._m3_write_kind='replace' if bool(valid[index]) else 'insert'
    return index

@torch.no_grad()
def consolidate(layer,adapter,task_id):
    residual=layer.lora_router[adapter].weight.detach().clone() if layer._m3_variant=='no_commit' else None
    layer._m3_write_kind=None
    changed=layer._m3_original_consolidate(adapter,task_id)
    if changed:
        if residual is not None:layer.lora_router[adapter].weight.copy_(residual)
        kind=layer._m3_write_kind or 'merge'
        layer._m3_boundary_counts[kind]+=1
        layer._m3_boundary_counts['commits']+=1
    return changed

def raw_router(layer,adapter):return layer.lora_router[adapter].weight.detach().float()
def never_merge(layer,*args,**kwargs):return 0.0

def bind_variant(layer,variant):
    if hasattr(layer,'_m3_variant'):
        if layer._m3_variant!=variant:raise RuntimeError('Cannot switch an active M3 variant')
        if variant=='no_retention':apply_unretained(layer)
        return
    layer._m3_variant=variant
    layer._m3_boundary_counts={'insert':0,'replace':0,'merge':0,'commits':0}
    layer._m3_original_consolidate=layer.consolidate_tsst_v2_state
    layer._m3_original_choose=layer._tsst_v2_choose_replacement
    layer.consolidate_tsst_v2_state=MethodType(consolidate,layer)
    layer._tsst_v2_choose_replacement=MethodType(choose_slot,layer)
    if variant=='no_commit':layer._tsst_v2_effective_router=MethodType(raw_router,layer)
    if variant=='fifo':layer._tsst_v2_key_similarity=MethodType(never_merge,layer)
    if variant=='no_retention':
        layer._m3_original_reset=layer.reset_for_new_task
        layer.reset_for_new_task=MethodType(unretained_reset,layer)
        apply_unretained(layer)

class M3ComponentIntegration(TsstV2RetainedIntegration):
    VARIANT=None

    def __init__(self,config):
        definition(self.VARIANT);super().__init__(config)

    def _apply_retention(self,model):
        if self.VARIANT!='no_retention':super()._apply_retention(model)
        count=0
        for layer in model.modules():
            if _is_tsst_v2_linear(layer):bind_variant(layer,self.VARIANT);count+=1
        if not count:raise RuntimeError('No TSST layers for M3 ablation')

    def _assert_policy(self,model):
        for layer in model.modules():
            if not _is_tsst_v2_linear(layer):continue
            if self.VARIANT!='no_retention':assert_layer_policy(layer)
            else:
                for _,expert,param in expert_parameters(layer):
                    assert param.requires_grad==(expert<=int(layer.cur_task))

    def configure_training_logging(self,*,args,state,optimizer=None,lr_scheduler=None):
        if self.VARIANT!='no_retention':
            return super().configure_training_logging(args=args,state=state,optimizer=optimizer,lr_scheduler=lr_scheduler)
        Tsst_v2Integration.configure_training_logging(self,args=args,state=state,optimizer=optimizer,lr_scheduler=lr_scheduler)
        root=self._model_ref;self._assert_policy(root)
        if self._retention_before is None:
            self._retention_before=retained_fingerprints(root)
            self._retention_output=Path(args.output_dir)/f'expert_retention_audit_rank{int(getattr(args,"process_index",0))}.json'
            self._retention_audit={'policy':'historical_trainable_future_frozen_v1','status':'training',
                'task':int(self.cur_task),'historical_freezing_disabled':True}
            self._write_audit()

    def on_step_end(self,model,context,loss=None):
        self._assert_policy(model)
        return SameIntegration.on_step_end(self,model,context,loss)

    def on_task_end(self,model,context,task_id):
        if self._retention_before is None:raise RuntimeError('Missing M3 training audit')
        if self.VARIANT not in ('no_commit','no_retention'):
            super().on_task_end(model,context,task_id)
        else:
            if self.VARIANT=='no_commit':
                SameIntegration.on_task_end(self,model,context,task_id)
                count=0
                for layer in model.modules():
                    if _is_tsst_v2_linear(layer):count+=int(layer.consolidate_tsst_v2_state(layer.active_adapter,task_id))
                if not count:raise RuntimeError('No raw-router boundary writes')
            else:Tsst_v2Integration.on_task_end(self,model,context,task_id)
            after=retained_fingerprints(model)
            changed=[key for key in self._retention_before.keys()|after.keys() if self._retention_before.get(key)!=after.get(key)]
            if changed and self.VARIANT!='no_retention':raise RuntimeError('Frozen historical experts changed')
            self._retention_audit.update(status='passed',changed_tensors=changed,
                retained_tensors_unchanged=not changed,historical_freezing_disabled=self.VARIANT=='no_retention')
            self._write_audit()

    def diagnostics(self,model):
        value=super().diagnostics(model)
        value['m3_component_definition']=definition(self.VARIANT)
        if self.VARIANT=='no_retention':value['architecture']['expert_retention_policy']='historical_trainable_future_frozen_v1'
        counts={'insert':0,'replace':0,'merge':0,'commits':0}
        for layer in model.modules():
            if _is_tsst_v2_linear(layer):
                for key in counts:counts[key]+=getattr(layer,'_m3_boundary_counts',{}).get(key,0)
        value['m3_boundary_operations_this_task']=counts
        return value

    def save_extra_state(self,output_dir,model=None):
        if self.VARIANT=='no_retention':
            result=Tsst_v2Integration.save_extra_state(self,output_dir,model=model)
            (Path(output_dir)/'expert_retention_policy.json').write_text(json.dumps({'policy':'historical_trainable_future_frozen_v1','task':int(self.cur_task)})+'\n')
        else:result=super().save_extra_state(output_dir,model=model)
        (Path(output_dir)/MARKER).write_text(json.dumps({'definition':definition(self.VARIANT),'task':int(self.cur_task)},indent=2)+'\n')
        return result

    def load_extra_state(self,load_dir,model=None):
        check_marker(load_dir,self.VARIANT)
        if self.VARIANT=='no_retention':
            result=Tsst_v2Integration.load_extra_state(self,load_dir,model=model)
            self._apply_retention(model if model is not None else self._model_ref)
            return result
        return super().load_extra_state(load_dir,model=model)
