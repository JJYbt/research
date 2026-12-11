"""MoELoRA plus all three TSST modules, including selective transfer and retention."""
from config.methods.moelora_ucit import *  # noqa: F401,F403
TRAIN_FLAG_OVERRIDES = dict(TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES['--method'] = 'moelora_tsst_m123'
