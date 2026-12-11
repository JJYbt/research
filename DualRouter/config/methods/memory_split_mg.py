"""Experiment profile for the independent MemorySplit-MG method.

Use the boolean flags below for ablation studies.  Keep the optimization budget
identical across variants; only one component should be disabled per run.
"""

from PEFT.utils.peft_scope_defaults import EXCLUDE_FOR_LLM_ONLY_INJECTION

TRAIN_FLAG_OVERRIDES = {
    "--method": "memory_split_mg",
    "--freeze_mm_mlp_adapter": "True",
    "--mm_projector_lr": "2e-5",
    "--num_train_epochs": "1",
    "--learning_rate": "2e-4",
    "--warmup_ratio": "0.03",
    "--lr_scheduler_type": "cosine",
    "--logging_steps": "1",
    "--model_max_length": "2048",
    "--dataloader_num_workers": "4",
    "--save_strategy": "steps",
    "--save_steps": "50",
    "--save_total_limit": "2",
}

TRAIN_EXTRA_ARGS: list[str] = []
INFER_DEFAULTS = {"batch_size": 1}

TRAIN_GRADIENT_ACCUMULATION_STEPS = {"coin": 1, "ucit": 1, "trigap": 1}
TRAIN_BATCH_SIZES = {
    "coin": {index: 12 for index in range(8)},
    "ucit": {index: 12 for index in range(6)},
    "trigap": {index: 12 for index in range(10)},
}
TRAIN_MAX_STEPS = {
    "coin": {index: None for index in range(8)},
    "ucit": {0: 500, 1: 834, 2: 834, 3: 623, 4: 834, 5: 834},
    "trigap": {index: None for index in range(10)},
}

METHOD_CONFIG = {
    "lora_dropout": 0.05,
    "peft_target_modules": "ffn",
    "exclude_module_path_segments": list(EXCLUDE_FOR_LLM_ONLY_INJECTION),
    # Full method.  Disable exactly one boolean for the matching ablation.
    "mg_mistake_gate_enabled": True,
    "mg_energy_gate_enabled": True,
    "mg_memory_gate_enabled": True,
    # RecMem-inspired short-term (subconscious) signatures and recurrence
    # triggered consolidation into a compact semantic adapter.
    "mg_recurrence_gate_enabled": True,
    "mg_recurrence_similarity": 0.70,
    "mg_recurrence_min_hits": 3,
    "mg_subconscious_capacity": 16,
    "mg_semantic_decay": 0.50,
    # Batch-level soft mistake gate. Every batch keeps a gradient; after the
    # warm-up, loss/EMA controls a bounded weight so hard batches are emphasised
    # without discarding easy batches. The trainer has no per-sample loss.
    "mg_loss_ema_decay": 0.95,
    "mg_loss_margin": 0.05,
    "mg_warmup_batches": 32,
    "mg_soft_gate_enabled": True,
    "mg_soft_gate_min_weight": 0.5,
    "mg_soft_gate_max_weight": 1.5,
    "mg_soft_gate_strength": 1.0,
    # Historical state is a bounded residual during training.  It is disabled
    # during evaluation by default so scoring follows the base/same path.
    "mg_memory_injection_scale": 0.05,
    "mg_memory_inference_enabled": False,
    # Historical read gate: retain at most Top-K high-mistake task adapters per
    # layer and skip reads below the layer's running input-energy baseline.
    "mg_memory_topk": 2,
    "mg_energy_ratio": 0.60,
    "mg_energy_ema_decay": 0.95,
    "mg_utility_floor": 0.05,
    "mg_log_interval": 50,
}

METHOD_CONFIG_BY_BENCHMARK = {
    "coin": {"lora_r": 64, "lora_alpha": 128},
    "ucit": {"lora_r": 48, "lora_alpha": 96},
    "trigap": {"lora_r": 80, "lora_alpha": 160},
}
