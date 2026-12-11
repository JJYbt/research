"""Identical BF16 generation context for all four corrected comparison groups."""
import torch
from . import cache_budget_model as worker

def compute_context(context):
    method=getattr(context.args,"method",None) or getattr(context.args,"clmethod",None)
    if method not in ("tsst_ablation_base","tsst_ablation_m1","tsst_ablation_m12","tsst_v2_retained"):
        raise RuntimeError("Unrecognized corrected cumulative inference identity")
    from config.backbone.registry import infer_precision_flags
    use8,use4,dtype=infer_precision_flags()
    if use8 or use4 or dtype!=torch.bfloat16:
        raise RuntimeError("All corrected groups require unquantized BF16 inference")
    return torch.autocast(device_type=next(context.model.parameters()).device.type,dtype=dtype)

if __name__=="__main__":
    worker.adapter_compute_context=compute_context
    worker.main()
