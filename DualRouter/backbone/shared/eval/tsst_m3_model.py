"""Identical BF16 and routing temperature for the four M3 controls."""
import os,torch
from . import tsst_m3_cache_budget_model as worker
def compute_context(context):
 from method.custom.tsst_m3_components import METHODS
 method=getattr(context.args,'method',None) or getattr(context.args,'clmethod',None)
 if method not in METHODS:raise RuntimeError('Unrecognized M3 evaluation method')
 if os.environ.get('PRISM_SAME_INFER_ROUTER_TEMPERATURE')!='1':raise RuntimeError('M3 evaluation requires route temperature 1')
 from config.backbone.registry import infer_precision_flags
 use8,use4,dtype=infer_precision_flags()
 if use8 or use4 or dtype!=torch.bfloat16:raise RuntimeError('M3 comparisons require BF16 without quantization')
 return torch.autocast(device_type=next(context.model.parameters()).device.type,dtype=dtype)
if __name__=='__main__':
 from scripts.tsst_m3_resident_infer import client
 client()
