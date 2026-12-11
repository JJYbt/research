"""MoELoRA plus Method 3.2: routing-state memory and spectral retrieval."""
from config.methods.moelora_ucit import *  # noqa: F401,F403
TRAIN_FLAG_OVERRIDES = dict(TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES['--method'] = 'moelora_tsst_m1'
