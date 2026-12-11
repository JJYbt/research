"""MoELoRA plus Method 3.2 and 3.3: memory and compatibility fusion."""
from config.methods.moelora_ucit import *  # noqa: F401,F403
TRAIN_FLAG_OVERRIDES = dict(TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES['--method'] = 'moelora_tsst_m12'
