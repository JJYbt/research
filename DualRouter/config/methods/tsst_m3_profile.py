"""Matched two-GPU training and inference profile; old runs remain separate."""
from pathlib import Path
from config.methods.tsst_corrected_profile import *
TRAIN_ENV_OVERRIDES=dict(TRAIN_ENV_OVERRIDES)
TRAIN_ENV_OVERRIDES['NCCL_DEBUG_FILE']=str(Path(__file__).resolve().parents[2]/'results/diagnostics/tsst_v2/result_remediation_20261019/ucit_ablation/m3_component_ablation/nccl_%h_%p.log')
INFER_DEFAULTS=dict(INFER_DEFAULTS)
INFER_DEFAULTS['batch_size']=16
