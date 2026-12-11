"""Read-only, same-step Adam/AdamW update attribution for ORB.

Reference implementations inspected before this project-owned adaptation:
ALLScAIP optimizer_diagnostics.py SHA256
fda7dcbc75dfb3ccc9c25700fad745aaa8f01c2464ab690bc5142ca88bbb3367;
eSEN optimizer_diagnostics.py SHA256
fd9c2ca68b772eef2fb6f4e277ede3faa21be0a1fabf67c2a8c39b8c2660363a.
Their source stays independent; this module never imports another project.

The joint-denominator ledger and conditional E/F Shapley ledger answer different
questions. Never add their entries together. Shapley fixes all other objectives
as background and replays four separately clipped updates from identical state.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Mapping, Sequence
from typing import Any

import torch


_RESERVED_TERMS = {
    "history_momentum", "weight_decay", "gradient_residual", "rounding_residual",
    "background", "replay_residual", "other_gradient", "confidence",
}


def _norm(vector: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(vector.double()).item())


def _sum(vectors, like: torch.Tensor) -> torch.Tensor:
    result = torch.zeros_like(like, dtype=torch.float64)
    for vector in vectors:
        result.add_(vector.double())
    return result


def _relative(error: torch.Tensor, reference: torch.Tensor) -> tuple[float, int]:
    denominator = _norm(reference)
    return (_norm(error) / denominator, 1) if denominator else (0.0, 0)


def _ledger_metrics(
    vectors: Mapping[str, torch.Tensor], actual: torch.Tensor, prefix: str,
    *, include_ef: bool,
) -> dict[str, float | int]:
    norms = {name: _norm(vector) for name, vector in vectors.items()}
    actual_norm = _norm(actual)
    actual_squared = float(torch.dot(actual.double(), actual.double()).item())
    result: dict[str, float | int] = {
        f"{prefix}/update_norm": actual_norm,
        f"{prefix}/full_signed_defined": int(actual_squared > 0),
    }
    for name, vector in vectors.items():
        result[f"{prefix}/{name}_norm"] = norms[name]
        result[f"{prefix}/{name}_full_signed_percent"] = (
            100.0 * float(torch.dot(vector.double(), actual.double()).item()) / actual_squared
            if actual_squared else 0.0
        )
    error = _sum(vectors.values(), actual) - actual.double()
    relative, defined = _relative(error, actual)
    result[f"{prefix}/reconstruction_absolute_error"] = _norm(error)
    result[f"{prefix}/reconstruction_relative_error"] = relative
    result[f"{prefix}/reconstruction_relative_defined"] = defined
    if include_ef:
        e, f = vectors["energy"].double(), vectors["forces"].double()
        ef = e + f
        ef_squared = float(torch.dot(ef, ef).item())
        norm_sum = norms["energy"] + norms["forces"]
        result.update({
            f"{prefix}/ef_norm_sum": norm_sum,
            f"{prefix}/ef_joint_update_norm": _norm(ef),
            f"{prefix}/ef_norm_defined": int(norm_sum > 0),
            f"{prefix}/ef_signed_defined": int(ef_squared > 0),
            f"{prefix}/ef_cosine_defined": int(norms["energy"] * norms["forces"] > 0),
            f"{prefix}/ef_cosine": (
                float(torch.dot(e, f).item()) / (norms["energy"] * norms["forces"])
                if norms["energy"] * norms["forces"] else 0.0
            ),
        })
        for name in ("energy", "forces"):
            result[f"{prefix}/{name}_ef_norm_percent"] = (
                100.0 * norms[name] / norm_sum if norm_sum else 0.0
            )
            result[f"{prefix}/{name}_ef_signed_percent"] = (
                100.0 * float(torch.dot(vectors[name].double(), ef).item()) / ef_squared
                if ef_squared else 0.0
            )
    if all(name in vectors for name in ("energy", "forces", "stress")):
        names = ("energy", "forces", "stress")
        joint = _sum((vectors[name] for name in names), actual)
        norm_sum = sum(norms[name] for name in names)
        squared = float(torch.dot(joint, joint).item())
        result[f"{prefix}/efs_norm_sum"] = norm_sum
        result[f"{prefix}/efs_norm_defined"] = int(norm_sum > 0)
        result[f"{prefix}/efs_signed_defined"] = int(squared > 0)
        for name in names:
            result[f"{prefix}/{name}_efs_norm_percent"] = 100 * norms[name] / norm_sum if norm_sum else 0.0
            result[f"{prefix}/{name}_efs_signed_percent"] = 100 * float(torch.dot(vectors[name].double(), joint).item()) / squared if squared else 0.0
    return result


class AdamUpdateProbe:
    """Snapshot before real clipping; call ``finish`` after one real step.

    ``components`` are weighted, accumulated, DDP-averaged FP32 gradients in
    exactly ``parameters`` order. Absent component gradients are zeros; real
    ``grad=None`` parameters retain that skip mask in every replay. No real
    parameter, gradient, optimizer state, buffer, or RNG is changed by the probe.
    """

    @torch.no_grad()
    def __init__(
        self, optimizer: torch.optim.Optimizer, parameters: Sequence[torch.Tensor],
        components: Mapping[str, torch.Tensor], clip_norm: float,
    ):
        self.started = time.perf_counter()
        self.optimizer = optimizer
        self.parameters = tuple(parameters)
        self.clip_norm = float(clip_norm)
        self.finished = False
        if type(optimizer) not in {torch.optim.Adam, torch.optim.AdamW}:
            raise TypeError("optimizer attribution supports exact torch Adam/AdamW only")
        if not math.isfinite(self.clip_norm) or self.clip_norm < 0:
            raise ValueError("clip_norm must be finite and nonnegative")
        if not self.parameters or len({id(p) for p in self.parameters}) != len(self.parameters):
            raise ValueError("optimizer attribution requires a nonempty unique parameter scope")
        if any(p.dtype != torch.float32 or p.layout != torch.strided for p in self.parameters):
            raise ValueError("optimizer attribution requires dense real FP32 parameters")
        if len({p.device for p in self.parameters}) != 1:
            raise ValueError("optimizer attribution requires one replicated parameter device")
        if not {"energy", "forces"}.issubset(components):
            raise ValueError("optimizer attribution requires energy and forces components")
        if any(not isinstance(k, str) or not k or "/" in k or k in _RESERVED_TERMS for k in components):
            raise ValueError("invalid or reserved optimizer component name")
        self.index = {id(p): i for i, p in enumerate(self.parameters)}
        self.slices = []
        offset = 0
        for parameter in self.parameters:
            self.slices.append(slice(offset, offset + parameter.numel()))
            offset += parameter.numel()
        self.size = offset
        self.groups = []
        ids = []
        for group in optimizer.param_groups:
            if any(bool(group.get(key, False)) for key in ("fused", "capturable", "differentiable")):
                raise ValueError("fused/capturable/differentiable Adam requires a separate attribution audit")
            if any(isinstance(group.get(key), torch.Tensor) for key in ("lr", "eps", "weight_decay")):
                raise ValueError("tensor optimizer hyperparameters are not supported")
            if any(isinstance(beta, torch.Tensor) for beta in group["betas"]):
                raise ValueError("tensor optimizer betas are not supported")
            ids.extend(id(p) for p in group["params"])
            self.groups.append({key: copy.deepcopy(value) for key, value in group.items() if key != "params"})
        if len(ids) != len(set(ids)) or set(ids) != set(self.index):
            raise ValueError("optimizer and component parameter scopes differ")
        self.group_indices = [
            [self.index[id(p)] for p in group["params"]] for group in optimizer.param_groups
        ]
        self.active = tuple(p.grad is not None for p in self.parameters)
        self.before = [p.detach().clone() for p in self.parameters]
        self.pre = self._grad_vector(self.parameters)
        self.components = {}
        for name, vector in components.items():
            if (not isinstance(vector, torch.Tensor) or vector.dtype != torch.float32
                    or vector.ndim != 1 or vector.numel() != self.size or vector.device != self.pre.device):
                raise ValueError(f"component {name} must match flat FP32 parameter scope")
            if not bool(torch.isfinite(vector).all()):
                raise FloatingPointError(f"nonfinite component gradient: {name}")
            self.components[name] = vector.detach().clone()
        for active, part in zip(self.active, self.slices, strict=True):
            if not active and any(bool(torch.count_nonzero(v[part])) for v in self.components.values()):
                raise ValueError("nonzero component on a grad=None parameter")
        self.old_state = copy.deepcopy(optimizer.state_dict())
        self.old_per_parameter = [copy.deepcopy(optimizer.state.get(p, {})) for p in self.parameters]

    def _grad_vector(self, parameters) -> torch.Tensor:
        gradients = []
        for parameter in parameters:
            gradient = parameter.grad
            if gradient is not None and (gradient.layout != torch.strided or gradient.dtype != torch.float32):
                raise ValueError("optimizer attribution requires dense FP32 gradients")
            gradients.append(torch.zeros_like(parameter) if gradient is None else gradient.detach())
        vector = torch.cat([value.reshape(-1) for value in gradients])
        if not bool(torch.isfinite(vector).all()):
            raise FloatingPointError("nonfinite real optimizer gradient")
        return vector

    def _clip_record(self, pre, clipped):
        squared = float(torch.dot(pre.double(), pre.double()).item())
        coefficient = float(torch.dot(pre.double(), clipped.double()).item()) / squared if squared else 1.0
        difference = clipped.double() - coefficient * pre.double()
        relative, defined = _relative(difference, clipped)
        return coefficient, relative, defined

    def _fixed_ledger(self, state_after, raw, clipped, actual, terms):
        """Freeze this branch's realized clipping and second moment denominator."""
        coefficient, clip_error, clip_defined = self._clip_record(raw, clipped)
        raw_terms = {name: value.double() for name, value in terms.items()}
        # Intentionally unlisted loss terms (including confidence) remain in
        # this measured remainder. It is not a numerical reconstruction error.
        raw_terms["other_gradient"] = raw.double() - _sum(raw_terms.values(), raw)
        ledger = {name: torch.zeros_like(actual, dtype=torch.float64) for name in raw_terms}
        ledger["history_momentum"] = torch.zeros_like(actual, dtype=torch.float64)
        ledger["weight_decay"] = torch.zeros_like(actual, dtype=torch.float64)
        formula_current = torch.zeros_like(actual, dtype=torch.float64)
        for group, indices in zip(self.groups, self.group_indices, strict=True):
            beta1, beta2 = group["betas"]
            lr, eps, wd = float(group["lr"]), float(group["eps"]), float(group["weight_decay"])
            sign = -1.0 if group.get("maximize", False) else 1.0
            decoupled = bool(group.get("decoupled_weight_decay", type(self.optimizer) is torch.optim.AdamW))
            for index in indices:
                if not self.active[index]:
                    continue
                part = self.slices[index]
                previous = self.before[index].double()
                state = state_after[index]
                step = int(state["step"])
                moment2 = state["max_exp_avg_sq" if group.get("amsgrad", False) else "exp_avg_sq"].double()
                denominator = moment2.sqrt() / math.sqrt(1.0 - beta2 ** step) + eps
                factor = -lr / ((1.0 - beta1 ** step) * denominator)
                old_m = self.old_per_parameter[index].get("exp_avg", torch.zeros_like(previous)).double()
                ledger["history_momentum"][part] = (factor * beta1 * old_m).reshape(-1)
                ledger["weight_decay"][part] = (
                    -lr * wd * previous if decoupled else factor * (1.0 - beta1) * wd * previous
                ).reshape(-1)
                for name, vector in raw_terms.items():
                    ledger[name][part] = (
                        factor * (1.0 - beta1) * coefficient * sign * vector[part].view_as(previous)
                    ).reshape(-1)
                formula_current[part] = (
                    factor * (1.0 - beta1) * sign * clipped[part].view_as(previous).double()
                ).reshape(-1)
        approximate = _sum(ledger.values(), actual)
        ledger["rounding_residual"] = actual.double() - approximate
        formula_error = actual.double() - ledger["history_momentum"] - ledger["weight_decay"] - formula_current
        relative, defined = _relative(formula_error, actual)
        return ledger, {
            "clip_coefficient": coefficient,
            "clip_scalar_relative_error": clip_error,
            "clip_scalar_relative_defined": clip_defined,
            "formula_absolute_error": _norm(formula_error),
            "formula_relative_error": relative,
            "formula_relative_defined": defined,
            "other_gradient_raw_norm": _norm(raw_terms["other_gradient"]),
            "other_gradient_raw_norm_over_full": _relative(raw_terms["other_gradient"], raw)[0],
            "other_gradient_raw_norm_over_full_defined": _relative(raw_terms["other_gradient"], raw)[1],
        }

    def _replay(self, vector):
        clones = [torch.nn.Parameter(value.clone()) for value in self.before]
        groups = [
            {**copy.deepcopy(group), "params": [clones[index] for index in indices]}
            for group, indices in zip(self.groups, self.group_indices, strict=True)
        ]
        shadow = type(self.optimizer)(groups)
        shadow.load_state_dict(copy.deepcopy(self.old_state))
        for parameter, active, part in zip(clones, self.active, self.slices, strict=True):
            parameter.grad = vector[part].view_as(parameter).clone() if active else None
        if self.clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(clones, self.clip_norm, error_if_nonfinite=True)
        clipped = self._grad_vector(clones)
        shadow.step()
        actual = torch.cat([
            (parameter.detach().double() - before.double()).reshape(-1)
            for parameter, before in zip(clones, self.before, strict=True)
        ])
        return actual, clipped, [shadow.state.get(parameter, {}) for parameter in clones]

    @torch.no_grad()
    def finish(self) -> dict[str, float | int]:
        if self.finished:
            raise RuntimeError("optimizer attribution probe already finished")
        self.finished = True
        if tuple(p.grad is not None for p in self.parameters) != self.active:
            raise RuntimeError("real optimizer gradient active mask changed during the step")
        steps = []
        for index, parameter in enumerate(self.parameters):
            if self.active[index]:
                old = int(self.old_per_parameter[index].get("step", 0))
                new = int(self.optimizer.state.get(parameter, {}).get("step", 0))
                if new != old + 1:
                    raise RuntimeError("attribution requires exactly one successful real optimizer step")
                steps.append(new)
            elif not torch.equal(parameter.detach(), self.before[index]):
                raise RuntimeError("grad=None parameter changed during the optimizer step")
        actual = torch.cat([
            (parameter.detach().double() - before.double()).reshape(-1)
            for parameter, before in zip(self.parameters, self.before, strict=True)
        ])
        if not bool(torch.isfinite(actual).all()):
            raise FloatingPointError("nonfinite optimizer update")
        clipped = self._grad_vector(self.parameters)
        after = [self.optimizer.state.get(parameter, {}) for parameter in self.parameters]
        ledger, extra = self._fixed_ledger(after, self.pre, clipped, actual, self.components)
        metrics = _ledger_metrics(ledger, actual, "optimizer_update", include_ef=True)
        metrics.update({f"optimizer_update/{name}": value for name, value in extra.items()})
        metrics.update({
            "optimizer_update/active_parameter_count": sum(self.active),
            "optimizer_update/skipped_parameter_count": len(self.active) - sum(self.active),
            "optimizer_update/optimizer_step_min": min(steps) if steps else 0,
            "optimizer_update/optimizer_step_max": max(steps) if steps else 0,
            "optimizer_update/method_version": 1,
        })

        background_gradient = self.pre - self.components["energy"] - self.components["forces"]
        background, background_clipped, background_state = self._replay(background_gradient)
        e, _, _ = self._replay(background_gradient + self.components["energy"])
        f, _, _ = self._replay(background_gradient + self.components["forces"])
        full, _, _ = self._replay(self.pre)
        phi = {
            "energy": 0.5 * ((e - background) + (full - f)),
            "forces": 0.5 * ((f - background) + (full - e)),
        }
        closure = phi["energy"] + phi["forces"] + background - full
        replay_error = actual - full
        metrics.update(_ledger_metrics({
            **phi, "background": background, "replay_residual": replay_error,
        }, actual, "optimizer_shapley", include_ef=True))
        metrics.update({
            "optimizer_shapley/background_update_norm": _norm(background),
            "optimizer_shapley/joint_replay_update_norm": _norm(full),
            "optimizer_shapley/closure_absolute_error": _norm(closure),
            "optimizer_shapley/closure_relative_error": _relative(closure, full)[0],
            "optimizer_shapley/closure_relative_defined": _relative(closure, full)[1],
            "optimizer_shapley/full_replay_vs_actual_absolute_error": _norm(replay_error),
            "optimizer_shapley/full_replay_vs_actual_relative_error": _relative(replay_error, actual)[0],
            "optimizer_shapley/full_replay_vs_actual_relative_defined": _relative(replay_error, actual)[1],
            "optimizer_shapley/counterfactual_branches": 4,
            "optimizer_shapley/conditional_background": 1,
            "optimizer_shapley/method_version": 1,
        })
        background_terms = {name: value for name, value in self.components.items() if name not in {"energy", "forces"}}
        background_ledger, background_extra = self._fixed_ledger(
            background_state, background_gradient, background_clipped, background, background_terms,
        )
        metrics.update(_ledger_metrics(background_ledger, background, "optimizer_shapley_background", include_ef=False))
        metrics.update({f"optimizer_shapley_background/{name}": value for name, value in background_extra.items()})
        # Three-player conditional Shapley: eight separately clipped Adam
        # counterfactuals from the SAME parameters, moments and step counter.
        # Other losses/history/decay remain the baseline, never normalized into EFS.
        if "stress" in self.components:
            names = ("energy", "forces", "stress")
            bg_gradient = self.pre.clone()
            for name in names:
                bg_gradient.sub_(self.components[name])
            branches = {}
            for mask in range(8):
                gradient = bg_gradient.clone()
                for i, name in enumerate(names):
                    if mask & (1 << i):
                        gradient.add_(self.components[name])
                # Real total avoids a subtract/add FP32 roundoff discrepancy.
                branches[mask] = full if mask == 7 else self._replay(gradient)[0]
            shares = {}
            for i, name in enumerate(names):
                share = torch.zeros_like(actual)
                for mask in range(8):
                    if not mask & (1 << i):
                        count = mask.bit_count()
                        weight = math.factorial(count) * math.factorial(2-count) / 6
                        share.add_(branches[mask | (1 << i)] - branches[mask], alpha=weight)
                shares[name] = share
            metrics.update(_ledger_metrics({**shares, "background": branches[0],
                "replay_residual": actual - full}, actual, "optimizer_shapley_efs", include_ef=False))
            closure = _sum(shares.values(), actual) + branches[0] - full
            metrics["optimizer_shapley_efs/closure_absolute_error"] = _norm(closure)
            metrics["optimizer_shapley_efs/closure_relative_error"] = _relative(closure, full)[0]
            metrics["optimizer_shapley_efs/full_replay_vs_actual_absolute_error"] = _norm(actual-full)
            metrics["optimizer_shapley_efs/counterfactual_branches"] = 8
        metrics["optimizer_update/probe_seconds"] = time.perf_counter() - self.started
        if not all(math.isfinite(float(value)) for value in metrics.values()):
            raise FloatingPointError("nonfinite optimizer attribution metric")
        return metrics
