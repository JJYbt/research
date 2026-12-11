"""UCIT benchmark configuration in the upstream continual-learning order.

The official UCIT/HiDe-LLaVA sequence is:
ImageNet-R -> ArxivQA -> VizWiz-Caption -> IconQA -> CLEVR-Math -> Flickr30k.
"""

from ..paths.common import CHECKPOINT_DIR, PROJECT_ROOT

UCIT_ROOT = f"{PROJECT_ROOT}/assets/data/ucit"
UCIT_INSTRUCTION_DIR = f"{UCIT_ROOT}/instructions"
UCIT_IMAGE_DIR = f"{UCIT_ROOT}/datasets"


def _task(cur_task, name, train_file, test_file, eval_file=None, previous_task=None):
    """Build a standard UCIT task entry with its own sequential checkpoint."""
    if eval_file is None:
        eval_file = test_file
    return {
        "cur_task": cur_task,
        "name": name,
        "train_data_path": f"{UCIT_INSTRUCTION_DIR}/{train_file}",
        "test_data_path": f"{UCIT_INSTRUCTION_DIR}/{test_file}",
        "eval_annotation_path": f"{UCIT_INSTRUCTION_DIR}/{eval_file}",
        "output_dir": f"{CHECKPOINT_DIR}/UCIT/Task{cur_task}_llava",
        "batch_size": 12,
        "image_folder": UCIT_IMAGE_DIR,
        "previous_task": (
            None if previous_task is None
            else f"{CHECKPOINT_DIR}/UCIT/Task{previous_task}_llava"
        ),
        "eval": {
            "inference_args": [],
            "eval_args": [
                "--annotation-file", "{eval_annotation_path}",
                "--result-file", "{result_file}",
                "--output-dir", "{output_dir}",
            ],
            "needs_conversion": False,
        },
    }


UCIT_TASKS = [
    _task(0, "ImageNet-R", "ImageNet-R/train.json", "ImageNet-R/test_3000.json"),
    _task(1, "ArxivQA", "ArxivQA/train_4w.json", "ArxivQA/test_3000.json", previous_task=0),
    _task(
        2,
        "Vizcap",
        "VizWiz/train.json",
        "VizWiz/test_3000.json",
        eval_file="VizWiz/val_coco_type_3000.json",
        previous_task=1,
    ),
    _task(3, "IconQA", "IconQA/train.json", "IconQA/test_3000.json", previous_task=2),
    _task(4, "CLEVR", "CLEVR-Math/train_4w.json", "CLEVR-Math/test_3000.json", previous_task=3),
    _task(
        5,
        "Flickr30k",
        "Flickr30k/train_brief_4w.json",
        "Flickr30k/test_3000.json",
        eval_file="Flickr30k/val_coco_type_3000.json",
        previous_task=4,
    ),
]
