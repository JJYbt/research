"""Two-card NVLink UCIT protocol shared by corrected cumulative groups."""
from pathlib import Path
from config.methods.tsst_v2_retained import *  # noqa: F401,F403

TRAIN_FLAG_OVERRIDES = dict(TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES.update({"--save_steps": "100", "--save_total_limit": "2", "--seed": "42"})
TRAIN_LAUNCHER_ARGS_BY_GPUS = {
    "0,1": ["--bind_cores_to_rank", "--bind_core_list", "0-19"],
    "0,1,2": ["--bind_cores_to_rank", "--bind_core_list", "0-29"],
}
TRAIN_ENV_OVERRIDES = dict(TRAIN_ENV_OVERRIDES)
TRAIN_ENV_OVERRIDES.update({
    "NCCL_P2P_DISABLE": "0", "NCCL_P2P_LEVEL": "NVL",
    "NCCL_DEBUG_FILE": str(Path(__file__).resolve().parents[2] /
        "results/diagnostics/tsst_v2/result_remediation_20261019/ucit_ablation/corrected_cumulative/nccl_%h_%p.log"),
})
TRAIN_GRADIENT_ACCUMULATION_STEPS = {"ucit": 3}
TRAIN_GLOBAL_BATCH_SIZE = {"ucit": 48}
TRAIN_BATCH_SIZES = {"ucit": {i: 8 for i in range(6)}}
INFER_DEFAULTS = dict(INFER_DEFAULTS)
INFER_DEFAULTS["batch_size"] = 16
