"""Isolated training profile for TSST's historical expert retention rule."""
from pathlib import Path as _Path

from config.methods.tsst_v2 import *  # noqa: F401,F403

TRAIN_FLAG_OVERRIDES = dict(TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "tsst_v2_retained"
# Reduce full ZeRO checkpoint I/O; task-final adapters/state are still saved.
TRAIN_FLAG_OVERRIDES["--save_steps"] = "100"
# Three A100s: 8 * 3 * 2 = global batch 48. Running Task0 keeps its loaded flags.
TRAIN_BATCH_SIZES = dict(TRAIN_BATCH_SIZES)
TRAIN_BATCH_SIZES["ucit"] = {task_id: 8 for task_id in range(6)}
# This host has GPU0/1 on NUMA0 (cores 0-19), GPU2 on NUMA1 (cores 20-39).
# Ten physical cores per rank place both CPU work and host allocations locally.
TRAIN_LAUNCHER_ARGS_BY_GPUS = {
    "0,1,2": ["--bind_cores_to_rank", "--bind_core_list", "0-29"],
}
# Let NCCL choose transports/algorithms from the real mixed NVLink/PCIe topology.
# Record initialization and channel selection; do not force an NVLink-only cutoff.
TRAIN_ENV_OVERRIDES = {
    "NCCL_P2P_DISABLE": "0",
    "NCCL_DEBUG": "INFO",
    "NCCL_DEBUG_SUBSYS": "INIT,GRAPH,P2P",
    "NCCL_DEBUG_FILE": str(
        _Path(__file__).resolve().parents[2]
        / "results/diagnostics/tsst_v2/result_remediation_20261019/nccl_logs/nccl_%h_%p.log"
    ),
}
METHOD_CONFIG = dict(METHOD_CONFIG)
INFER_DEFAULTS = dict(INFER_DEFAULTS)
# Match the author's default and remove batch-composition confounding.
INFER_DEFAULTS["batch_size"] = 1
