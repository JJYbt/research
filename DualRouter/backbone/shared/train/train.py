import os
import sys
import subprocess
import pathlib
import re
import json
import time
import random
from pathlib import Path

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
_current_file = Path(__file__).absolute()
_project_root = _current_file.parent.parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from core import (
    load_config,
    load_model_for_train,
    save_model,
    make_supervised_data_module,
)
from backbone.shared.train.trainer import MLLMTrainer
from method.base.callback import CLTrainerCallback  # noqa: F401

local_rank = None


def _patch_zero2_gradient_accumulation():
    """Avoid Accelerate's unsupported ``no_sync`` path with DeepSpeed ZeRO-2."""
    try:
        import contextlib
        import deepspeed.runtime.engine as ds_engine

        original_no_sync = getattr(ds_engine.DeepSpeedEngine, "no_sync", None)
        if original_no_sync is None or getattr(original_no_sync, "_prism_zero2_safe", False):
            return

        @contextlib.contextmanager
        def zero2_safe_no_sync(self):
            try:
                stage = int(self.zero_optimization_stage())
            except Exception:
                stage = None
            if stage == 2:
                # ZeRO-2 rejects no_sync; synchronize micro-batches and let
                # DeepSpeed defer the optimizer update at the accumulation boundary.
                yield
            else:
                with original_no_sync(self):
                    yield

        zero2_safe_no_sync._prism_zero2_safe = True
        ds_engine.DeepSpeedEngine.no_sync = zero2_safe_no_sync
    except Exception as exc:
        if local_rank in (0, -1):
            print(f"Warning: could not install ZeRO-2 accumulation patch: {exc}")


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def _latest_resume_checkpoint(output_dir):
    """Return the newest numeric Trainer checkpoint, ignoring partial folders."""
    candidates = []
    for path in pathlib.Path(output_dir).glob("checkpoint-*"):
        match = re.fullmatch(r"checkpoint-(\d+)", path.name)
        if match and path.is_dir():
            # Trainer writes trainer_state.json only after the checkpoint is usable.
            if (path / "trainer_state.json").is_file():
                candidates.append((int(match.group(1)), path))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def _write_training_complete_marker(training_args, model_args, trainer):
    """Mark a task complete only after its final adapter/state was saved."""
    if training_args.local_rank not in (0, -1):
        return
    path = pathlib.Path(training_args.output_dir) / "training_complete.json"
    payload = {
        "task": int(getattr(model_args, "cur_task", -1)),
        "global_step": int(getattr(getattr(trainer, "state", None), "global_step", 0)),
        "output_dir": str(training_args.output_dir),
        "completed_at": time.time(),
    }
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def _restore_method_extra_state(model, checkpoint):
    """Restore method buffers not handled by Trainer's model-state loader."""
    integration = getattr(model, "_integration", None)
    if integration is None:
        integration = getattr(model, "integration", None)
    loader = getattr(integration, "load_extra_state", None)
    if not callable(loader):
        return
    restored = loader(str(checkpoint), model=model)
    rank0_print(f"Method extra state restored: {bool(restored)}")


def _patch_trainer_rng_loader(trainer):
    """Restore trusted Trainer RNG state under PyTorch 2.6+.

    Transformers 4.31 calls ``torch.load(rng_state.pth)`` without specifying
    ``weights_only``. PyTorch 2.6 now defaults to the restricted weights-only
    loader, while Trainer RNG files contain Python/NumPy RNG objects. Patch
    only this Trainer method; model, optimizer, and SAME state loads are not
    affected.
    """
    import numpy as np
    import torch

    def load_rng_state(resume_from_checkpoint):
        process_index = int(getattr(trainer.args, "process_index", getattr(trainer.args, "local_rank", 0)))
        world_size = int(getattr(trainer.args, "world_size", 1))
        if world_size > 1:
            rng_file = os.path.join(
                resume_from_checkpoint, f"rng_state_{process_index}.pth"
            )
        else:
            rng_file = os.path.join(resume_from_checkpoint, "rng_state.pth")

        if not os.path.isfile(rng_file):
            # Match Trainer's behavior for checkpoints created without RNG state.
            return

        checkpoint_rng_state = torch.load(
            rng_file, map_location="cpu", weights_only=False
        )
        if "python" in checkpoint_rng_state:
            random.setstate(checkpoint_rng_state["python"])
        if "numpy" in checkpoint_rng_state:
            np.random.set_state(checkpoint_rng_state["numpy"])
        if "cpu" in checkpoint_rng_state:
            torch.random.set_rng_state(checkpoint_rng_state["cpu"])
        if torch.cuda.is_available() and "cuda" in checkpoint_rng_state:
            torch.cuda.random.set_rng_state_all(checkpoint_rng_state["cuda"])

    trainer._load_rng_state = load_rng_state


def _patch_trainer_scheduler_resume(trainer):
    """Keep the LR scheduler aligned with a resumed Trainer global step.

    Transformers 4.31 + DeepSpeed can restore the optimizer while leaving a
    newly-created scheduler at warmup step 0.  That makes a resumed task jump
    back to the initial LR even though ``trainer_state.json`` reports a later
    ``global_step``.  After the native optimizer/scheduler load, advance only
    a lagging scheduler to the saved step; a correctly restored scheduler is
    left untouched.
    """
    original = getattr(trainer, "_load_optimizer_and_scheduler", None)
    if not callable(original) or getattr(original, "_prism_scheduler_resume", False):
        return

    def load_optimizer_and_scheduler(resume_from_checkpoint):
        original(resume_from_checkpoint)

        # Transformers calls this hook even for a fresh run with
        # ``resume_from_checkpoint=None``.  There is no trainer_state.json to
        # inspect in that case; leave the freshly-created scheduler untouched.
        if not resume_from_checkpoint:
            return

        state_file = os.path.join(resume_from_checkpoint, "trainer_state.json")
        try:
            with open(state_file, "r", encoding="utf-8") as handle:
                saved_step = int(json.load(handle).get("global_step", 0))
        except Exception:
            return
        if saved_step <= 0:
            return

        scheduler = getattr(trainer, "lr_scheduler", None)
        if scheduler is None:
            return
        current_step = getattr(scheduler, "last_epoch", None)
        if current_step is None:
            return
        try:
            current_step = int(current_step)
        except (TypeError, ValueError):
            return
        if current_step >= saved_step:
            return

        try:
            # ``step(saved_step)`` sets the scheduler to the last completed
            # optimizer step; the next optimizer update advances normally.
            scheduler.step(saved_step)
            rank0_print(
                f"Aligned LR scheduler after resume: global_step={saved_step} "
                f"previous_scheduler_step={current_step}"
            )
        except Exception as exc:
            rank0_print(f"Warning: could not align LR scheduler after resume: {exc}")

    load_optimizer_and_scheduler._prism_scheduler_resume = True
    trainer._load_optimizer_and_scheduler = load_optimizer_and_scheduler

def train():
    global local_rank

    # run.py passes PYPRISM_LOG_LEVEL in the subprocess env (see cmd_train). Apply early so
    # third-party imports that configured logging do not leave handlers at INFO/TRAIN-only.
    import os

    from backbone.shared.runtime_logging import configure_prism_logging_from_env

    configure_prism_logging_from_env("TRAIN")

    from backbone.shared.train.checkpoint_use_reentrant_patch import (
        apply_gradient_checkpoint_use_reentrant_false,
    )

    apply_gradient_checkpoint_use_reentrant_false()

    try:
        import deepspeed.runtime.utils as _ds_util

        _ds_util.see_memory_usage = lambda msg, force=False: None
    except Exception:
        pass

    model_args, data_args, training_args = load_config()
    local_rank = training_args.local_rank
    model, tokenizer, data_args = load_model_for_train(model_args, data_args, training_args)

    data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)

    # CLIntegration.on_training_batch_end etc. are dispatched from MLLMTrainer.training_step.
    cl_cb = CLTrainerCallback(model_args, model)
    trainer = MLLMTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        callbacks=[cl_cb],
        **data_module,
    )
    cl_cb.trainer = trainer
    _patch_trainer_rng_loader(trainer)
    _patch_trainer_scheduler_resume(trainer)
    _patch_zero2_gradient_accumulation()
    resume_checkpoint = _latest_resume_checkpoint(training_args.output_dir)
    if resume_checkpoint is not None:
        rank0_print(f"Resuming from checkpoint: {resume_checkpoint}")
        _restore_method_extra_state(model, resume_checkpoint)
        trainer.train(resume_from_checkpoint=str(resume_checkpoint))
    else:
        trainer.train()

    trainer.save_state()
    rank0_print("Training completed, saving model...")

    save_model(model, training_args, trainer=trainer)
    _write_training_complete_marker(training_args, model_args, trainer)

    if training_args.local_rank == 0 or training_args.local_rank == -1:
        rank0_print("Cleaning intermediate checkpoints...")
        remove_dir = training_args.output_dir
        subprocess.run(
            f"find {remove_dir} -maxdepth 1 -type d -name 'checkpoint-*' -exec rm -rf {{}} +",
            shell=True
        )
        rank0_print("Done!")

if __name__ == "__main__":
    train()
