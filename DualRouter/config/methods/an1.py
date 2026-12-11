"""AN1: modified SAME/TSST with temporary-to-long-term consolidation."""

from config.methods.same import *  # noqa: F401,F403

# Keep all SAME architecture/training defaults, but isolate checkpoints/logs.
TRAIN_FLAG_OVERRIDES = dict(TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "an1"
TRAIN_FLAG_OVERRIDES["--save_steps"] = "10"

# Requested fair UCIT smoke profile: 6 x 4 GPUs x accumulation 2 = global 48.
TRAIN_BATCH_SIZES = dict(TRAIN_BATCH_SIZES)
TRAIN_BATCH_SIZES["ucit"] = {index: 6 for index in range(6)}
TRAIN_GRADIENT_ACCUMULATION_STEPS = dict(TRAIN_GRADIENT_ACCUMULATION_STEPS)
TRAIN_GRADIENT_ACCUMULATION_STEPS["ucit"] = 2
TRAIN_GLOBAL_BATCH_SIZE = dict(TRAIN_GLOBAL_BATCH_SIZE)
TRAIN_GLOBAL_BATCH_SIZE["ucit"] = 48

# The smoke run uses --max-train-samples 500 and the inherited one-epoch
# schedule.  Do not repeat the subset through a historical fixed max_steps.
TRAIN_MAX_STEPS = {}

METHOD_CONFIG = dict(METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "an1_long_term_decay": 0.95,
        "an1_consolidation_energy_ratio": 0.95,
        "an1_min_candidate_energy": 1e-6,
        "an1_recurrence_threshold": 0.70,
        "an1_recurrence_bonus": 0.25,
        "an1_min_observations": 2,
    }
)
