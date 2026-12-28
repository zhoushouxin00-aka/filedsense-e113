"""Global weight-mutation epoch counter & zero-intrusion optimizer/fused-AdamW hooks.

Solves the catastrophic stale-weight-cache bug where raw-pointer CUDA optimizers
(such as fused CUDA optimizers writing directly via p.data_ptr<float>())
mutate parameter tensors in-place without incrementing PyTorch tensor ._version.

Every BF16/FP16 weight cache keys on BOTH (w._version, get_weight_epoch()) and
bypasses the cache during CUDA Graph capture. Zero edits to source/.
"""
from __future__ import annotations

import inspect
import sys
from functools import wraps
from typing import Any, Iterable
import weakref

import torch

_WEIGHT_EPOCH: int = 0
_HOOK_UNWINDS: list[tuple[Any, str, Any, bool]] = []


def _record_hook(obj: Any, attr: str, orig: Any, *, is_instance: bool = True) -> None:
    if is_instance:
        _HOOK_UNWINDS[:] = [
            entry
            for entry in _HOOK_UNWINDS
            if not isinstance(entry[0], weakref.ReferenceType) or entry[0]() is not None
        ]
    try:
        ref = weakref.ref(obj) if is_instance else obj
    except TypeError:
        ref = obj
    was_in_dict = bool(is_instance and attr in getattr(obj, "__dict__", {}))
    if is_instance and not was_in_dict:
        stored_orig: Any = None
    elif is_instance and inspect.ismethod(orig) and getattr(orig, "__self__", None) is obj:
        stored_orig = weakref.WeakMethod(orig)
    else:
        stored_orig = orig
    _HOOK_UNWINDS.append((ref, attr, stored_orig, was_in_dict))


def get_weight_epoch() -> int:
    """Return the monotonically increasing host-side weight-mutation epoch."""
    return _WEIGHT_EPOCH


def _increment_tensor_versions(params: Iterable[torch.Tensor]) -> None:
    """Pure C++ host-side _version bump (0 GPU syncs) for tensors mutated via raw data_ptr."""
    inc = getattr(torch.autograd.graph, "increment_version", None)
    if inc is None:
        return
    plist = [p for p in params if isinstance(p, torch.Tensor)]
    if not plist:
        return
    try:
        inc(plist)
    except Exception:
        for p in plist:
            try:
                inc(p)
            except Exception:
                pass


def bump_weight_epoch(params: Iterable[torch.Tensor] | None = None) -> int:
    """Increment global weight epoch and optionally bump ._version on mutated params."""
    global _WEIGHT_EPOCH
    _WEIGHT_EPOCH += 1
    if params is not None:
        _increment_tensor_versions(params)
    return _WEIGHT_EPOCH


def _collect_fused_plan_params(runner: Any, trainer: Any) -> list[torch.Tensor]:
    plan = getattr(runner, "_cached", None)
    if plan is None:
        return []
    params: list[torch.Tensor] = []
    mp = getattr(plan, "model_params", None)
    if mp:
        params.extend(mp)
    if getattr(trainer, "ema_model", None) is not None:
        ep = getattr(plan, "ema_params", None)
        if ep:
            params.extend(ep)
    return params


def _find_fused_runner_from_update_stream() -> Any:
    pus = sys.modules.get("parameter_update_stream")
    if pus is None:
        return None
    install_fn = getattr(pus, "install", None)
    # Also scan module globals or trainer_module._step_optimizer closures.
    for obj in list(vars(pus).values()):
        if hasattr(obj, "step_both") and hasattr(obj, "ops"):
            return obj
    try:
        from orbv3_repro.training import trainer as T

        fn = getattr(T.Trainer, "_step_optimizer", None)
        while fn is not None:
            for cell in getattr(fn, "__closure__", None) or ():
                val = cell.cell_contents
                if hasattr(val, "step_both") and hasattr(val, "ops"):
                    return val
            fn = getattr(fn, "__wrapped__", None)
    except Exception:
        pass
    _ = install_fn
    return None


def _hook_fused_adamw_class() -> bool:
    """Hook FusedAdamWEmaRunner.step_both at the class level (zero edits to source/)."""
    mod = sys.modules.get("fused_adamw_ema")
    if mod is None:
        return False
    cls = getattr(mod, "FusedAdamWEmaRunner", None)
    if cls is None:
        return False
    orig = getattr(cls, "step_both", None)
    if orig is None or getattr(orig, "_e113_weight_epoch_hooked", False):
        return True

    @wraps(orig)
    def _epoch_step_both(self, trainer, raw_model):
        depth = getattr(self, "_e113_epoch_depth", 0)
        self._e113_epoch_depth = depth + 1
        try:
            ok = orig(self, trainer, raw_model)
        finally:
            self._e113_epoch_depth = depth
        if ok and depth == 0:
            params = _collect_fused_plan_params(self, trainer)
            bump_weight_epoch(params if params else None)
        return ok

    _epoch_step_both._e113_weight_epoch_hooked = True
    _record_hook(cls, "step_both", orig, is_instance=False)
    cls.step_both = _epoch_step_both
    return True


def _hook_fused_runner_instance(runner: Any) -> None:
    """Ensure an already-created FusedAdamWEmaRunner instance bumps weight_epoch on step_both."""
    if runner is None:
        return
    # Always hook the class too so future instances are automatically covered.
    cls = type(runner)
    cls_fn = getattr(cls, "step_both", None)
    if cls_fn is not None and not getattr(cls_fn, "_e113_weight_epoch_hooked", False):
        @wraps(cls_fn)
        def _cls_epoch_step_both(self, trainer, raw_model):
            depth = getattr(self, "_e113_epoch_depth", 0)
            self._e113_epoch_depth = depth + 1
            try:
                ok = cls_fn(self, trainer, raw_model)
            finally:
                self._e113_epoch_depth = depth
            if ok and depth == 0:
                params = _collect_fused_plan_params(self, trainer)
                bump_weight_epoch(params if params else None)
            return ok

        _cls_epoch_step_both._e113_weight_epoch_hooked = True
        _record_hook(cls, "step_both", cls_fn, is_instance=False)
        cls.step_both = _cls_epoch_step_both

    # If the instance already replaced runner.step_both with a bound wrapper (e.g. lazy_step_both)
    # that does NOT wrap our class hook, wrap the instance attribute as well.
    inst_dict = getattr(runner, "__dict__", {})
    if "step_both" in inst_dict:
        cur = inst_dict["step_both"]
        # Check wrapped chain for _e113_weight_epoch_hooked
        probe = cur
        already = False
        while probe is not None:
            if getattr(probe, "_e113_weight_epoch_hooked", False):
                already = True
                break
            probe = getattr(probe, "__wrapped__", None)
        if not already:
            @wraps(cur)
            def _inst_epoch_step_both(trainer, raw_model):
                depth = getattr(runner, "_e113_epoch_depth", 0)
                runner._e113_epoch_depth = depth + 1
                try:
                    ok = cur(trainer, raw_model)
                finally:
                    runner._e113_epoch_depth = depth
                if ok and depth == 0:
                    params = _collect_fused_plan_params(runner, trainer)
                    bump_weight_epoch(params if params else None)
                return ok

            _inst_epoch_step_both._e113_weight_epoch_hooked = True
            _record_hook(runner, "step_both", cur, is_instance=True)
            runner.step_both = _inst_epoch_step_both


def _hook_optimizer(optimizer: Any) -> None:
    if optimizer is None:
        return
    inst_dict = getattr(optimizer, "__dict__", {})
    orig_step = getattr(optimizer, "step", None)
    if orig_step is not None and not getattr(orig_step, "_e113_weight_epoch_hooked", False):
        if "step" not in inst_dict and inspect.ismethod(orig_step) and orig_step.__self__ is optimizer:
            _step_func = orig_step.__func__
            _opt_ref = weakref.ref(optimizer)

            @wraps(_step_func)
            def _epoch_step(*args, **kwargs):
                opt = _opt_ref()
                if opt is None:
                    raise RuntimeError("optimizer was garbage collected")
                ret = _step_func(opt, *args, **kwargs)
                bump_weight_epoch()
                return ret
        else:
            @wraps(orig_step)
            def _epoch_step(*args, **kwargs):
                ret = orig_step(*args, **kwargs)
                bump_weight_epoch()
                return ret

        _epoch_step._e113_weight_epoch_hooked = True
        _record_hook(optimizer, "step", orig_step, is_instance=True)
        optimizer.step = _epoch_step

    orig_load = getattr(optimizer, "load_state_dict", None)
    if orig_load is not None and not getattr(orig_load, "_e113_weight_epoch_hooked", False):
        if "load_state_dict" not in inst_dict and inspect.ismethod(orig_load) and orig_load.__self__ is optimizer:
            _load_func = orig_load.__func__
            _opt_ref2 = weakref.ref(optimizer)

            @wraps(_load_func)
            def _epoch_load_state_dict(*args, **kwargs):
                opt = _opt_ref2()
                if opt is None:
                    raise RuntimeError("optimizer was garbage collected")
                ret = _load_func(opt, *args, **kwargs)
                bump_weight_epoch()
                return ret
        else:
            @wraps(orig_load)
            def _epoch_load_state_dict(*args, **kwargs):
                ret = orig_load(*args, **kwargs)
                bump_weight_epoch()
                return ret

        _epoch_load_state_dict._e113_weight_epoch_hooked = True
        _record_hook(optimizer, "load_state_dict", orig_load, is_instance=True)
        optimizer.load_state_dict = _epoch_load_state_dict


def _hook_module_load_state_dict(mod: Any) -> None:
    if mod is None:
        return
    inst_dict = getattr(mod, "__dict__", {})
    orig_load = getattr(mod, "load_state_dict", None)
    if orig_load is not None and not getattr(orig_load, "_e113_weight_epoch_hooked", False):
        if "load_state_dict" not in inst_dict and inspect.ismethod(orig_load) and orig_load.__self__ is mod:
            _load_func = orig_load.__func__
            _mod_ref = weakref.ref(mod)

            @wraps(_load_func)
            def _epoch_mod_load_state_dict(*args, **kwargs):
                m = _mod_ref()
                if m is None:
                    raise RuntimeError("module was garbage collected")
                ret = _load_func(m, *args, **kwargs)
                bump_weight_epoch()
                return ret
        else:
            @wraps(orig_load)
            def _epoch_mod_load_state_dict(*args, **kwargs):
                ret = orig_load(*args, **kwargs)
                bump_weight_epoch()
                return ret

        _epoch_mod_load_state_dict._e113_weight_epoch_hooked = True
        _record_hook(mod, "load_state_dict", orig_load, is_instance=True)
        mod.load_state_dict = _epoch_mod_load_state_dict


def uninstall_weight_epoch_hooks() -> None:
    """Restore all optimizer/module/runner weight-epoch hooks idempotently."""
    while _HOOK_UNWINDS:
        ref, attr, orig, was_in_dict = _HOOK_UNWINDS.pop()
        obj = ref() if isinstance(ref, weakref.ReferenceType) else ref
        if obj is None:
            continue
        try:
            if was_in_dict or not isinstance(ref, weakref.ReferenceType):
                val = orig() if isinstance(orig, weakref.WeakMethod) else orig
                if val is not None:
                    setattr(obj, attr, val)
                elif attr in getattr(obj, "__dict__", {}):
                    delattr(obj, attr)
            elif attr in getattr(obj, "__dict__", {}):
                delattr(obj, attr)
        except Exception:
            pass


def install_weight_epoch_hooks(
    *,
    trainer: Any = None,
    optimizer: Any = None,
    model: Any = None,
    fused_runner: Any = None,
) -> None:
    """Idempotently attach weight-epoch invalidation hooks to optimizer, model, and fused_adamw_ema."""
    _hook_fused_adamw_class()
    if fused_runner is None:
        fused_runner = _find_fused_runner_from_update_stream()
    if fused_runner is not None:
        _hook_fused_runner_instance(fused_runner)

    if trainer is not None:
        if optimizer is None:
            optimizer = getattr(trainer, "optimizer", None)
        if model is None:
            model = getattr(trainer, "model", None)
        ema_model = getattr(trainer, "ema_model", None)
        if ema_model is not None:
            _hook_module_load_state_dict(ema_model)

    if optimizer is not None:
        _hook_optimizer(optimizer)
    if model is not None:
        _hook_module_load_state_dict(model)
        inner = getattr(model, "module", None)
        if inner is not None:
            _hook_module_load_state_dict(inner)
