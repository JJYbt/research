"""AN1: dual-store consolidation inside the modified SAME/TSST method.

AN1 deliberately keeps SAME's model architecture, router and top-k forward
unchanged.  The existing current-task SAME buffers form the temporary store;
at a task boundary they are consolidated into a bounded, persistent subspace
instead of overwriting the previous task's subspace.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import torch

from method.base.context import CLContext
from method.custom.same.integration import SameIntegration, _is_same_linear
from method.factory import CLMethodFactory


@CLMethodFactory.register("an1")
class An1Integration(SameIntegration):
    """Modified SAME with an explicit temporary/long-term state split.

    Temporary store (reset for a new task): ``cov_U/S``, ``cov_alpha``,
    ``utilization``, ``importance``, expert masks and SAME runtime counters.

    Long-term store (loaded across tasks): ``cov_U_prev/S_prev``, router
    prototypes, adapter/router parameters and AN1's long-term expert stats.
    """

    _AN1_STATE_FILE = "an1_dual_store.pt"
    _AN1_STATE_VERSION = 1
    _AN1_BUFFER_MARKERS = (
        "an1_importance_long",
        "an1_utilization_long",
        "an1_task_count",
    )
    # Do not carry SAME's temporary ``importance_`` into a new task.  AN1 has
    # an explicit long-term copy, while an exact checkpoint resume restores
    # both stores through ``carry_buffer_markers`` below.
    _CROSS_TASK_BUFFER_MARKERS = (
        "cov_U_prev",
        "cov_S_prev",
        "cov_prev_valid",
    ) + _AN1_BUFFER_MARKERS

    def __init__(self, config: Any):
        super().__init__(config)
        self.long_term_decay = float(getattr(config, "an1_long_term_decay", 0.95))
        self.consolidation_energy_ratio = float(
            getattr(config, "an1_consolidation_energy_ratio", 0.95)
        )
        self.min_candidate_energy = float(
            getattr(config, "an1_min_candidate_energy", 1e-6)
        )
        self.recurrence_threshold = float(
            getattr(config, "an1_recurrence_threshold", 0.70)
        )
        self.recurrence_bonus = float(getattr(config, "an1_recurrence_bonus", 0.25))
        self.min_observations = int(getattr(config, "an1_min_observations", 2))

        if not 0.0 <= self.long_term_decay <= 1.0:
            raise ValueError("an1_long_term_decay must be in [0, 1]")
        if not 0.0 < self.consolidation_energy_ratio <= 1.0:
            raise ValueError("an1_consolidation_energy_ratio must be in (0, 1]")
        if self.min_observations < 1:
            raise ValueError("an1_min_observations must be >= 1")

        self._an1_last_consolidated_task: Optional[int] = None
        self._an1_consolidation_history: List[Dict[str, Any]] = []
        self._an1_logging_patched = False

    def carry_buffer_markers(self) -> tuple[str, ...]:
        """Both stores are needed for an exact same-task checkpoint resume."""
        return super().carry_buffer_markers() + self._AN1_BUFFER_MARKERS

    @staticmethod
    def _adapter_name(module: Any) -> Optional[str]:
        adapter = getattr(module, "active_adapter", None)
        if isinstance(adapter, (list, tuple)):
            adapter = adapter[0] if adapter else None
        return adapter if isinstance(adapter, str) and adapter else None

    def initialize_model(self, model) -> None:
        super().initialize_model(model)
        for module in model.modules():
            if not _is_same_linear(module):
                continue
            adapter = self._adapter_name(module)
            if adapter is None:
                continue
            expert_num = int(getattr(module, "expert_num", self.task_num))
            device = next(module.parameters()).device
            dtype = getattr(module, f"importance_{adapter}").dtype
            module.register_buffer(
                f"an1_importance_long_{adapter}",
                torch.full((expert_num,), 1.0 / max(1, expert_num), device=device, dtype=dtype),
            )
            module.register_buffer(
                f"an1_utilization_long_{adapter}",
                torch.full((expert_num,), 1.0 / max(1, expert_num), device=device, dtype=dtype),
            )
            module.register_buffer(
                f"an1_task_count_{adapter}", torch.zeros((), device=device, dtype=torch.long)
            )

    @staticmethod
    def _normalise_distribution(value: torch.Tensor) -> torch.Tensor:
        value = value.detach().float().clamp_min(0)
        total = value.sum()
        if not bool(torch.isfinite(total).item()) or float(total.item()) <= 1e-12:
            return torch.full_like(value, 1.0 / max(1, value.numel()))
        return value / total

    @staticmethod
    def _active_basis(
        U: torch.Tensor, S: torch.Tensor, min_energy: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        s = S.detach().float()
        mask = torch.isfinite(s) & (s.square() > float(min_energy))
        indices = torch.nonzero(mask, as_tuple=False).flatten()
        if indices.numel() == 0:
            return U.detach().float()[:, :0], s[:0]
        return U.detach().float().index_select(1, indices), s.index_select(0, indices)

    @staticmethod
    def _merge_low_rank_covariances(
        previous_u: torch.Tensor,
        previous_s: torch.Tensor,
        current_u: torch.Tensor,
        current_s: torch.Tensor,
        *,
        previous_weight: float,
        current_weight: float,
        max_components: int,
        energy_ratio: float,
        min_energy: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """Merge two low-rank covariance factors without forming a d x d matrix."""
        pu, ps = An1Integration._active_basis(previous_u, previous_s, min_energy)
        cu, cs = An1Integration._active_basis(current_u, current_s, min_energy)

        factors: List[torch.Tensor] = []
        if ps.numel() and previous_weight > 0:
            factors.append(pu * ps.unsqueeze(0) * math.sqrt(previous_weight))
        if cs.numel() and current_weight > 0:
            factors.append(cu * cs.unsqueeze(0) * math.sqrt(current_weight))
        if not factors:
            return previous_u.detach().clone(), previous_s.detach().clone(), 0

        work_device = current_u.device
        B = torch.cat([x.to(device=work_device, dtype=torch.float32) for x in factors], dim=1)
        # B B^T is the merged covariance.  Decompose the small B^T B Gram
        # matrix, then lift its eigenvectors back into feature space.
        gram = B.transpose(0, 1) @ B
        eigenvalues, eigenvectors = torch.linalg.eigh(gram)
        order = torch.argsort(eigenvalues, descending=True)
        eigenvalues = eigenvalues.index_select(0, order).clamp_min(0)
        eigenvectors = eigenvectors.index_select(1, order)
        singular = torch.sqrt(eigenvalues)

        nonzero = singular.square() > float(min_energy)
        singular = singular[nonzero]
        eigenvectors = eigenvectors[:, nonzero]
        if singular.numel() == 0:
            return previous_u.detach().clone(), previous_s.detach().clone(), 0

        energy = singular.square()
        cumulative = torch.cumsum(energy, dim=0) / energy.sum().clamp_min(1e-12)
        required = int(torch.searchsorted(cumulative, torch.tensor(energy_ratio, device=cumulative.device)).item()) + 1
        rank = max(1, min(int(max_components), required, int(singular.numel())))
        singular = singular[:rank]
        eigenvectors = eigenvectors[:, :rank]
        merged_u = B @ (eigenvectors / singular.unsqueeze(0).clamp_min(1e-12))
        # Remove small numerical loss of orthogonality before persisting.
        merged_u, _ = torch.linalg.qr(merged_u, mode="reduced")

        out_u = torch.zeros_like(previous_u)
        out_s = torch.zeros_like(previous_s)
        out_u[:, :rank].copy_(merged_u[:, :rank].to(device=out_u.device, dtype=out_u.dtype))
        out_s[:rank].copy_(singular[:rank].to(device=out_s.device, dtype=out_s.dtype))
        return out_u, out_s, rank

    def _consolidate_layer(self, module: Any) -> Optional[Dict[str, Any]]:
        adapter = self._adapter_name(module)
        if adapter is None:
            return None

        current_step = int(getattr(module, "current_step", 0))
        current_u = getattr(module, f"cov_U_{adapter}")
        current_s = getattr(module, f"cov_S_{adapter}")
        previous_u = getattr(module, f"cov_U_prev_{adapter}")
        previous_s = getattr(module, f"cov_S_prev_{adapter}")
        current_energy = float(current_s.detach().float().square().sum().item())
        if current_step < self.min_observations or current_energy <= self.min_candidate_energy:
            return {
                "status": "skipped",
                "reason": "insufficient_observations_or_energy",
                "observations": current_step,
                "current_energy": current_energy,
            }

        task_count_buf = getattr(module, f"an1_task_count_{adapter}")
        task_count = int(task_count_buf.detach().cpu().item())
        current_util = self._normalise_distribution(getattr(module, f"utilization_{adapter}"))
        current_imp = self._normalise_distribution(getattr(module, f"importance_{adapter}"))
        long_util = self._normalise_distribution(getattr(module, f"an1_utilization_long_{adapter}"))
        long_imp = self._normalise_distribution(getattr(module, f"an1_importance_long_{adapter}"))

        recurrence = 0.0
        candidate_weight = 1.0
        if task_count > 0:
            recurrence = float(
                torch.nn.functional.cosine_similarity(
                    current_util.unsqueeze(0), long_util.unsqueeze(0), dim=1
                ).item()
            )
            if recurrence >= self.recurrence_threshold:
                candidate_weight += self.recurrence_bonus * recurrence

        merged_u, merged_s, rank = self._merge_low_rank_covariances(
            previous_u,
            previous_s,
            current_u,
            current_s,
            previous_weight=(self.long_term_decay if task_count > 0 else 0.0),
            current_weight=candidate_weight,
            max_components=int(getattr(module, "max_components", previous_s.numel())),
            energy_ratio=self.consolidation_energy_ratio,
            min_energy=self.min_candidate_energy,
        )
        if rank == 0:
            return {
                "status": "skipped",
                "reason": "empty_merged_subspace",
                "observations": current_step,
                "current_energy": current_energy,
            }

        setattr(module, f"cov_U_prev_{adapter}", merged_u)
        setattr(module, f"cov_S_prev_{adapter}", merged_s)
        valid = getattr(module, f"cov_prev_valid_{adapter}")
        setattr(module, f"cov_prev_valid_{adapter}", torch.ones_like(valid, dtype=torch.bool))

        if task_count == 0:
            next_util, next_imp = current_util, current_imp
        else:
            decay = self.long_term_decay
            next_util = self._normalise_distribution(decay * long_util + (1.0 - decay) * current_util)
            next_imp = self._normalise_distribution(decay * long_imp + (1.0 - decay) * current_imp)
        long_util_buf = getattr(module, f"an1_utilization_long_{adapter}")
        long_imp_buf = getattr(module, f"an1_importance_long_{adapter}")
        setattr(
            module,
            f"an1_utilization_long_{adapter}",
            next_util.to(device=long_util_buf.device, dtype=long_util_buf.dtype),
        )
        setattr(
            module,
            f"an1_importance_long_{adapter}",
            next_imp.to(device=long_imp_buf.device, dtype=long_imp_buf.dtype),
        )
        setattr(module, f"an1_task_count_{adapter}", task_count_buf + 1)
        return {
            "status": "consolidated",
            "observations": current_step,
            "current_energy": current_energy,
            "long_rank": rank,
            "recurrence": recurrence,
            "candidate_weight": candidate_weight,
            "task_count": task_count + 1,
        }

    def _consolidate_an1_long_term(self, model: Any, task_id: int) -> Dict[str, Any]:
        if self._an1_last_consolidated_task == int(task_id):
            return {
                "task": int(task_id),
                "status": "already_consolidated",
                "layers": 0,
                "consolidated": 0,
                "skipped": 0,
            }

        layer_records: Dict[str, Any] = {}
        for name, module in model.named_modules():
            if _is_same_linear(module):
                record = self._consolidate_layer(module)
                if record is not None:
                    layer_records[name] = record
        consolidated = sum(x.get("status") == "consolidated" for x in layer_records.values())
        record = {
            "task": int(task_id),
            "status": "consolidated" if consolidated else "skipped",
            "layers": len(layer_records),
            "consolidated": int(consolidated),
            "skipped": int(len(layer_records) - consolidated),
            "layer_records": layer_records,
        }
        self._an1_last_consolidated_task = int(task_id)
        self._an1_consolidation_history.append(record)
        return record

    def _snapshot_same_carry_buffers(self, model: Any) -> None:
        """Idempotent AN1 consolidation used by SAME's final-save hook."""
        task_id = int(getattr(self.config, "cur_task", self.cur_task))
        self._consolidate_an1_long_term(model, task_id)

    def on_forward_end(self, model, outputs: Any, context: CLContext) -> Any:
        """Require genuine long-term state instead of fabricating it on task > 0."""
        task_id = int(getattr(self.config, "cur_task", getattr(self, "cur_task", 0)))
        if (
            task_id >= 1
            and getattr(model, "training", False)
            and not getattr(self, "_same_fwd_bootstrap_done", False)
        ):
            if not self._any_same_cov_prev_valid(model):
                raise RuntimeError(
                    "AN1 task>0 requires the previous task's long-term store; "
                    "cov_prev_valid is False on every SAME layer."
                )
            self._same_fwd_bootstrap_done = True
        return outputs

    def on_task_end(self, model, context: CLContext, task_id: int) -> None:
        self._consolidate_an1_long_term(model, int(task_id))
        self.save_training_summary()

    def configure_training_logging(self, *, args: Any, state: Any, optimizer: Any = None, lr_scheduler: Any = None) -> None:
        super().configure_training_logging(
            args=args, state=state, optimizer=optimizer, lr_scheduler=lr_scheduler
        )
        if self._an1_logging_patched:
            return
        local_rank = int(getattr(args, "local_rank", -1))
        if local_rank not in (-1, 0) or not self._same_training_output_dir:
            return
        path = os.path.join(self._same_training_output_dir, "training_config.json")
        if not os.path.isfile(path):
            return
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        payload["method"] = "an1"
        payload["an1_dual_store_config"] = self._an1_config_payload()
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=True, indent=2)
        self._an1_logging_patched = True

    def _an1_config_payload(self) -> Dict[str, Any]:
        return {
            "long_term_decay": self.long_term_decay,
            "consolidation_energy_ratio": self.consolidation_energy_ratio,
            "min_candidate_energy": self.min_candidate_energy,
            "recurrence_threshold": self.recurrence_threshold,
            "recurrence_bonus": self.recurrence_bonus,
            "min_observations": self.min_observations,
            "forward": "unchanged SAME top-k routing",
        }

    def save_training_summary(self) -> str | None:
        path = super().save_training_summary()
        if path and os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            payload["method"] = "an1"
            payload["an1_dual_store"] = {
                "config": self._an1_config_payload(),
                "last_consolidated_task": self._an1_last_consolidated_task,
                "history": self._an1_consolidation_history,
            }
            payload.setdefault("files", {})["routing_diagnostics"] = "an1_diagnostics.json"
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=True, indent=2)
        return path

    def diagnostics(self, model: Any) -> Dict[str, Any]:
        payload = super().diagnostics(model)
        payload["method"] = "an1"
        payload["an1_dual_store"] = {
            "config": self._an1_config_payload(),
            "last_consolidated_task": self._an1_last_consolidated_task,
            "history": self._an1_consolidation_history,
        }
        return payload

    def save_diagnostics(
        self, output_dir: str, model=None, *, filename: str = "an1_diagnostics.json"
    ) -> str | None:
        return super().save_diagnostics(output_dir, model, filename=filename)

    def save_extra_state(self, output_dir: str, model=None) -> bool:
        saved = super().save_extra_state(output_dir, model=model)
        payload = {
            "version": self._AN1_STATE_VERSION,
            "last_consolidated_task": self._an1_last_consolidated_task,
            "consolidation_history": self._an1_consolidation_history,
            "config": self._an1_config_payload(),
        }
        torch.save(payload, os.path.join(output_dir, self._AN1_STATE_FILE))
        return bool(saved)

    def load_extra_state(self, load_dir: str, model=None) -> bool:
        loaded = super().load_extra_state(load_dir, model=model)
        path = os.path.join(load_dir, self._AN1_STATE_FILE)
        if os.path.isfile(path):
            payload = torch.load(path, map_location="cpu")
            if isinstance(payload, dict):
                history = payload.get("consolidation_history", [])
                if isinstance(history, list):
                    self._an1_consolidation_history = history
                last = payload.get("last_consolidated_task")
                self._an1_last_consolidated_task = int(last) if last is not None else None
        return loaded
