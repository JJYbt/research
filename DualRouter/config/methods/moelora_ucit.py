"""MoELoRA with SAME-paper UCIT budget: FFN-only, rank 8 per expert."""
from config.methods.moelora import *  # noqa: F401,F403
from config.methods.tsst_v2_retained import TRAIN_LAUNCHER_ARGS_BY_GPUS, TRAIN_ENV_OVERRIDES
TRAIN_LAUNCHER_ARGS_BY_GPUS = dict(TRAIN_LAUNCHER_ARGS_BY_GPUS)
TRAIN_LAUNCHER_ARGS_BY_GPUS['1,2'] = ['--bind_cores_to_rank', '--bind_core_list', '10-29']
TRAIN_LAUNCHER_ARGS_BY_GPUS['0,2'] = ['--bind_cores_to_rank', '--bind_core_list', '0-9,20-29']

TRAIN_FLAG_OVERRIDES = dict(TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES.update({'--method': 'moelora_ucit', '--save_strategy': 'steps',
                             '--save_steps': '100', '--save_total_limit': '2'})
TRAIN_BATCH_SIZES = dict(TRAIN_BATCH_SIZES)
TRAIN_BATCH_SIZES['ucit'] = {i: 8 for i in range(6)}
TRAIN_GRADIENT_ACCUMULATION_STEPS = {'ucit': -1}
TRAIN_GLOBAL_BATCH_SIZE = {'ucit': 48}
METHOD_CONFIG = dict(METHOD_CONFIG)
METHOD_CONFIG['peft_target_modules'] = 'ffn'
METHOD_CONFIG_BY_BENCHMARK = dict(METHOD_CONFIG_BY_BENCHMARK)
METHOD_CONFIG_BY_BENCHMARK['ucit'] = {'lora_r': 48, 'lora_alpha': 96}
