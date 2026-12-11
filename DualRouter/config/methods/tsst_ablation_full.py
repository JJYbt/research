from config.methods.tsst_corrected_profile import *  # noqa: F401,F403
TRAIN_FLAG_OVERRIDES = dict(TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "tsst_ablation_full"
