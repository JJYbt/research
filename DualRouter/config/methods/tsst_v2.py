"""TSST v2: spectral memory retrieval plus residual task routing."""

from config.methods.same import *  # noqa: F401,F403

TRAIN_FLAG_OVERRIDES = dict(TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "tsst_v2"
TRAIN_FLAG_OVERRIDES["--save_steps"] = "10"

# Two-GPU UCIT profile: 8 * 2 * 3 = global batch 48.
TRAIN_BATCH_SIZES = dict(TRAIN_BATCH_SIZES)
TRAIN_BATCH_SIZES["ucit"] = {task_id: 8 for task_id in range(6)}
TRAIN_GRADIENT_ACCUMULATION_STEPS = dict(TRAIN_GRADIENT_ACCUMULATION_STEPS)
TRAIN_GRADIENT_ACCUMULATION_STEPS["ucit"] = -1
TRAIN_GLOBAL_BATCH_SIZE = dict(TRAIN_GLOBAL_BATCH_SIZE)
TRAIN_GLOBAL_BATCH_SIZE["ucit"] = 48
TRAIN_MAX_STEPS = {}

METHOD_CONFIG = dict(METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "tsst_v2_memory_capacity": 4,
        "tsst_v2_retrieval_top_k": 2,
        "tsst_v2_key_rank": 8,
        "tsst_v2_key_temperature": 0.20,
        "tsst_v2_gate_max": 0.35,
        "tsst_v2_prior_strength": 0.25,
        "tsst_v2_residual_scale": 1.0,
        "tsst_v2_memory_decay": 0.90,
        "tsst_v2_key_merge_threshold": 0.90,
        "tsst_v2_value_merge_threshold": 0.85,
        "tsst_v2_gate_sample_size": 128,
        # The server enforces a 24-GiB floor per training process.  Batch 8
        # peaks around 23 GiB, so keep a small rank-local, non-checkpoint tensor.
        "tsst_v2_process_reserve_gb": 2.0,
    }
)
