"""Optional CUDA allocator cache budget for this server's GPU process policy.

Temporary uninitialized storage is immediately released to PyTorch's cache. It
adds no model state, consumes no RNG, and remains reusable by real activations.
"""
import os

import torch
from transformers import TrainerCallback


def warm_cuda_allocator_cache():
    target_mib = int(os.environ.get("PRISM_CUDA_CACHE_FLOOR_MIB", "0"))
    if target_mib <= 0 or not torch.cuda.is_available():
        return None
    device = torch.cuda.current_device()
    target = target_mib * 1024**2
    reserved = torch.cuda.memory_reserved(device)
    if reserved >= target:
        return None
    allocated = torch.cuda.memory_allocated(device)
    # Request target-live bytes, since a smaller request could be satisfied
    # entirely by the existing cache and leave its total reservation unchanged.
    temporary = torch.empty(max(1, target - allocated), dtype=torch.uint8,
                            device=torch.device("cuda", device))
    del temporary
    after = torch.cuda.memory_reserved(device)
    if after < target:
        raise RuntimeError("CUDA allocator did not retain the requested cache budget")
    report = {"device": device, "target_mib": target_mib,
              "reserved_before_mib": reserved // 1024**2,
              "reserved_after_mib": after // 1024**2,
              "live_mib": torch.cuda.memory_allocated(device) // 1024**2}
    print(f"PRISM_CUDA_CACHE_FLOOR {report}", flush=True)
    return report


class CudaCacheFloorCallback(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        warm_cuda_allocator_cache()

    def on_step_end(self, args, state, control, **kwargs):
        warm_cuda_allocator_cache()

    def on_substep_end(self, args, state, control, **kwargs):
        warm_cuda_allocator_cache()

    def on_save(self, args, state, control, **kwargs):
        warm_cuda_allocator_cache()
