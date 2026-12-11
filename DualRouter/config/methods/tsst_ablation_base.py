from config.methods.moelora_ucit import *  # noqa: F401,F403
from config.methods.tsst_corrected_profile import (
    TRAIN_LAUNCHER_ARGS_BY_GPUS, TRAIN_ENV_OVERRIDES,
    TRAIN_GRADIENT_ACCUMULATION_STEPS, TRAIN_GLOBAL_BATCH_SIZE, TRAIN_BATCH_SIZES,
)
TRAIN_FLAG_OVERRIDES = dict(TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES.update({"--method": "tsst_ablation_base", "--seed": "42"})
INFER_DEFAULTS = {"batch_size": 16}
