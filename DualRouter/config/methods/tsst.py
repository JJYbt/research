"""Architecture-level TSST-SAME experimental configuration."""

from config.methods.same import *  # noqa: F401,F403

TRAIN_FLAG_OVERRIDES = dict(TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "tsst"
# Checkpoint frequently enough to survive the server's pre-emption window.
# With gradient accumulation, this is an optimizer-step interval (not a
# dataloader iteration), so 10 gives a usable checkpoint well before a job is
# automatically killed.
TRAIN_FLAG_OVERRIDES["--save_steps"] = "10"

# Fair UCIT profile: 6 examples/GPU x 4 GPUs x accumulation 2 = global 48.
TRAIN_BATCH_SIZES = dict(TRAIN_BATCH_SIZES)
TRAIN_BATCH_SIZES["ucit"] = {task_id: 6 for task_id in range(6)}
TRAIN_GRADIENT_ACCUMULATION_STEPS = dict(TRAIN_GRADIENT_ACCUMULATION_STEPS)
TRAIN_GRADIENT_ACCUMULATION_STEPS["ucit"] = 2
TRAIN_GLOBAL_BATCH_SIZE = dict(TRAIN_GLOBAL_BATCH_SIZE)
TRAIN_GLOBAL_BATCH_SIZE["ucit"] = 48
TRAIN_MAX_STEPS = {}

METHOD_CONFIG = dict(METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "tsst_arch_enabled": True,
        "tsst_slow_decay": 0.9,
        "tsst_gate_max": 0.35,
        "tsst_slow_temperature": 1.0,
        "tsst_prior_strength": 0.25,
        "tsst_gate_sample_size": 128,
    }
)
