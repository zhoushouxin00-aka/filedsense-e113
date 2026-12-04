"""Keep the native EMA update without CUDA reads for a known positive counter."""

from functools import wraps
from inspect import unwrap
from weakref import WeakKeyDictionary

import torch
from torch.optim import swa_utils


def install() -> None:
    """Install before the profiler tags AveragedModel.update_parameters."""
    original = swa_utils.AveragedModel.update_parameters
    if getattr(original, "_e113_cached_ema_counter", False):
        raise ValueError("The cached EMA counter is already installed")
    if torch.__version__.split("+", 1)[0] != "2.11.0":
        raise ValueError("The cached EMA counter requires the audited PyTorch 2.11.0 update")

    ema_code = unwrap(swa_utils.get_ema_multi_avg_fn()).__code__
    counters = WeakKeyDictionary()
    max_count = torch.iinfo(torch.int64).max

    @wraps(original)
    def update_parameters(self, model):
        fn = self.multi_avg_fn
        if (type(self) is not swa_utils.AveragedModel or self.use_buffers
                or getattr(unwrap(fn), "__code__", None) is not ema_code):
            return original(self, model)
        counter = self.n_averaged
        if counter.dtype != torch.int64 or counter.ndim != 0 or counter.is_inference():
            return original(self, model)
        cached = counters.get(self)
        if cached is None or cached[0] is not counter or cached[1] != counter._version:
            count = int(counter.item())
        else:
            count = cached[2]
        if not 0 < count < max_count:
            counters.pop(self, None)
            return original(self, model)

        averaged = []
        current = []
        for averaged_parameter, current_parameter in zip(self.parameters(), model.parameters()):
            averaged.append(averaged_parameter.detach())
            current.append(current_parameter.detach().to(averaged_parameter.device))
        groups = swa_utils._group_tensors_by_device_and_dtype([averaged, current])
        for (device, _), ([averaged_parameters, current_parameters], _) in groups.items():
            fn(averaged_parameters, current_parameters, counter.to(device))
        for averaged_buffer, current_buffer in zip(self.module.buffers(), model.buffers(), strict=True):
            averaged_buffer.detach().copy_(current_buffer.detach().to(averaged_buffer.device))
        self.n_averaged += 1
        # Ordinary in-place changes and load_state_dict invalidate the version
        # or tensor identity and cause the next update to re-read the counter.
        counters[self] = counter, counter._version, count + 1

    update_parameters._e113_cached_ema_counter = True
    swa_utils.AveragedModel.update_parameters = update_parameters
