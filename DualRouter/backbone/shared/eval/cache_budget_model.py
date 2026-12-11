"""Opt-in inference worker using the unchanged adapters and generation code."""
import os
from contextlib import nullcontext

import torch

from .model_unified import build_parser, build_registry
from .model_unified import DefaultMethod
from .model_mllm_cl_dcl import DCLMethod
from core.gpu_cache_floor import warm_cuda_allocator_cache


def adapter_compute_context(context):
    """Match BF16 training autocast while keeping loaded FP32 adapter weights."""
    method = getattr(context.args, "method", None) or getattr(context.args, "clmethod", None)
    if method not in ("moelora_ucit", "moelora_tsst_m1", "moelora_tsst_m12", "moelora_tsst_m123"):
        return nullcontext()
    from config.backbone.registry import infer_precision_flags
    use8, use4, dtype = infer_precision_flags()
    if use8 or use4 or dtype not in (torch.bfloat16, torch.float16):
        raise RuntimeError("MoELoRA evaluation requires the configured unquantized mixed precision")
    device = next(context.model.parameters()).device.type
    return torch.autocast(device_type=device, dtype=dtype)


class UserBatchedDCLMethod(DCLMethod):
    """Explicit user batch override, confined to this queue's optional entry."""

    def add_arguments(self, parser):
        super().add_arguments(parser)
        parser.add_argument("--allow-batched-eval", action="store_true")

    def prepare_args(self, args):
        if not args.allow_batched_eval:
            return super().prepare_args(args)
        DefaultMethod.prepare_args(self, args)
        if args.batch_size != 12 or args.temperature != 0 or args.conv_mode != "vicuna_v1":
            raise ValueError("User DCL batch override requires batch12, temperature0, vicuna_v1")
        if args.load_4bit or args.load_8bit:
            raise ValueError("Quantization is outside this DCL evaluation protocol")
        from config import run_config
        run_config.INFER_PRECISION = "fp16"
        print("USER_BATCH_OVERRIDE DCL batch12; author batch1 recipe differs; prompts/scoring unchanged", flush=True)


def main():
    os.environ["PRISM_CUDA_CACHE_FLOOR_MIB"] = "24704"
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible:
        raise RuntimeError("Scoped inference workers require one explicit visible GPU")
    warm_cuda_allocator_cache()
    registry = build_registry()
    registry._methods["mllm_cl_dcl"] = UserBatchedDCLMethod()
    args = build_parser(registry).parse_args()
    method = registry._methods[args._method]
    method.prepare_args(args)
    engine = method.build_engine(args)
    adapter = engine.adapter
    original_ready = adapter.on_model_ready
    original_batch = adapter.infer_batch

    def ready(context):
        original_ready(context)
        warm_cuda_allocator_cache()

    def batch(samples, context):
        with adapter_compute_context(context):
            outputs = original_batch(samples, context)
        warm_cuda_allocator_cache()
        return outputs

    adapter.on_model_ready = ready
    adapter.infer_batch = batch
    engine.run(args)


if __name__ == "__main__":
    main()
