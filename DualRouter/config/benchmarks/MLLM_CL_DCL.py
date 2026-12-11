"""MLLM-CL's released five-domain DCL sequence, without subsampling."""
from ..paths.common import CHECKPOINT_DIR, PROJECT_ROOT

DOMAINS = ("RS", "Med", "AD", "Sci", "Fin")
EPOCHS = (1, 3, 1, 2, 1)
TRAIN_ROWS = (60000, 22842, 60000, 30747, 59954)
TEST_ROWS = (10000, 9790, 10000, 7687, 9992)
DCL_ROOT = f"{PROJECT_ROOT}/assets/data/mllm_cl"


def _task(index, domain):
    folder = f"{DCL_ROOT}/domain/{domain}"
    return {
        "cur_task": index, "name": f"DCL-{domain}",
        "train_data_path": f"{folder}/train.json", "test_data_path": f"{folder}/test.json",
        "eval_annotation_path": f"{folder}/test.json", "image_folder": folder,
        "output_dir": f"{CHECKPOINT_DIR}/mllm_cl_dcl/Task{index}_llava",
        "previous_task": None if index == 0 else f"{CHECKPOINT_DIR}/mllm_cl_dcl/Task{index - 1}_llava",
        "batch_size": 4, "epochs": EPOCHS[index], "global_batch_size": 64,
        "train_rows": TRAIN_ROWS[index], "test_rows": TEST_ROWS[index],
        "eval": {
            "inference_args": ["--dcl-domain", domain, "--max-new-tokens", "128"],
            "eval_args": ["--annotation-file", "{eval_annotation_path}", "--domain", domain],
            "needs_conversion": False,
        },
    }


MLLM_CL_DCL_TASKS = [_task(i, domain) for i, domain in enumerate(DOMAINS)]
