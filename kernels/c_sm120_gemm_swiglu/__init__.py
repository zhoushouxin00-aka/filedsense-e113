from __future__ import annotations

from collections import Counter
from pathlib import Path
import threading as _threading
import weakref as _weakref
import torch

_HERE = Path(__file__).resolve().parent
_SO_PATH = _HERE / "lib_c_sm120_gemm_swiglu.so"
_LIB_LOADED = False

SM120_SWIGLU_COUNTS: Counter = Counter()

_VALID_ACT_QUANT = ("none", "fp16_p", "sfp16_p_dh", "sfp16_all")
_ACT_QUANT_MODE: str = "none"
_ACT_QUANT_TUPLES = {
    "none": (0, 0, 0),
    "fp16_p": (1, 0, 0),
    "sfp16_p_dh": (2, 2, 0),
    "sfp16_all": (2, 2, 2),
}


def get_c_sm120_act_quant() -> str:
    return _ACT_QUANT_MODE


def get_c_sm120_act_quant_modes() -> tuple[int, int, int]:
    return _ACT_QUANT_TUPLES[_ACT_QUANT_MODE]


def set_c_sm120_act_quant(mode: str) -> None:
    global _ACT_QUANT_MODE
    if mode not in _VALID_ACT_QUANT:
        raise ValueError(f"Unknown c_sm120_act_quant={mode!r}; expected one of {_VALID_ACT_QUANT}")
    if mode != "none":
        load_sm120_gemm_swiglu_library()
    _ACT_QUANT_MODE = mode


def load_sm120_gemm_swiglu_library() -> None:
    global _LIB_LOADED
    if _LIB_LOADED:
        return
    if not hasattr(torch.ops.c_sm120_gemm_swiglu, "tf32_w1_swiglu_fwd"):
        if not _SO_PATH.is_file():
            raise FileNotFoundError(
                f"Missing compiled extension {_SO_PATH}. Build with: python {_HERE / build.py}"
            )
        torch.ops.load_library(str(_SO_PATH))
    _LIB_LOADED = True


def get_sm120_swiglu_stats() -> dict[str, int]:
    return {
        "edge_w1_fwd": int(SM120_SWIGLU_COUNTS["edge_w1_fwd"]),
        "edge_w2_fwd": int(SM120_SWIGLU_COUNTS["edge_w2_fwd"]),
        "edge_w2b_b1": int(SM120_SWIGLU_COUNTS["edge_w2b_b1"]),
        "edge_bf16_gb2": int(SM120_SWIGLU_COUNTS["edge_bf16_gb2"]),
        "edge_w2_b2": int(SM120_SWIGLU_COUNTS["edge_w2_b2"]),
        "edge_w2b_acc": int(SM120_SWIGLU_COUNTS["edge_w2b_acc"]),
        "node_w1_fwd": int(SM120_SWIGLU_COUNTS["node_w1_fwd"]),
        "node_w2b_b1": int(SM120_SWIGLU_COUNTS["node_w2b_b1"]),
        "node_w1_gb2": int(SM120_SWIGLU_COUNTS["node_w1_gb2"]),
        "node_w2b_acc": int(SM120_SWIGLU_COUNTS["node_w2b_acc"]),
        "act_quant_hits": int(SM120_SWIGLU_COUNTS["act_quant_hits"]),
        "fallback": int(SM120_SWIGLU_COUNTS["fallback"]),
    }


def reset_sm120_swiglu_stats() -> None:
    SM120_SWIGLU_COUNTS.clear()


def format_sm120_swiglu_stats(rank: str = "0") -> str:
    st = get_sm120_swiglu_stats()
    return (
        f"E113_C_SM120_SWIGLU rank={rank} "
        f"edge_w1_fwd={st['edge_w1_fwd']} edge_w2_fwd={st['edge_w2_fwd']} "
        f"edge_w2b_b1={st['edge_w2b_b1']} edge_bf16_gb2={st['edge_bf16_gb2']} "
        f"edge_w2_b2={st['edge_w2_b2']} edge_w2b_acc={st['edge_w2b_acc']} "
        f"node_w1_fwd={st['node_w1_fwd']} node_w2b_b1={st['node_w2b_b1']} "
        f"node_w1_gb2={st['node_w1_gb2']} node_w2b_acc={st['node_w2b_acc']} "
        f"act_quant_hits={st['act_quant_hits']} fallback={st['fallback']}"
    )


_W_F16_CACHE: dict[tuple, tuple] = {}
_W_F16_LOCK = _threading.Lock()


def _get_weight_epoch() -> int:
    try:
        from mixprec.weight_epoch import get_weight_epoch
        return get_weight_epoch()
    except Exception:
        return 0


def get_f16_weight(w: torch.Tensor) -> torch.Tensor:
    """Weakref-, version-, weight-epoch-, strided-view-, and multi-stream-safe cached FP16 copy."""
    if not w.is_cuda:
        return w.detach().to(torch.float16).contiguous()
    dev_idx = int(w.device.index or 0)
    with torch.cuda.device(dev_idx):
        if torch.cuda.is_current_stream_capturing():
            return w.detach().to(dtype=torch.float16, memory_format=torch.contiguous_format, copy=True)
        base = w._base if w._base is not None else w
        cur_stream = torch.cuda.current_stream(dev_idx)
        key = (id(base), w.data_ptr(), tuple(w.shape), tuple(w.stride()), dev_idx)
        ver = (int(base._version), int(w._version), _get_weight_epoch())
        with _W_F16_LOCK:
            entry = _W_F16_CACHE.get(key)
            if entry is not None:
                wref, e_ver, e_buf, prod_stream, ready_ev = entry
                if wref() is base and e_ver == ver:
                    if cur_stream != prod_stream:
                        cur_stream.wait_event(ready_ev)
                        e_buf.record_stream(cur_stream)
                    return e_buf
        # P0-4: Always allocate a fresh owned immutable FP16 buffer on miss or version/epoch bump
        # (copy=True prevents aliasing an already-contiguous FP16 source tensor!).
        w_h = w.detach().to(dtype=torch.float16, memory_format=torch.contiguous_format, copy=True)
        ready_ev = torch.cuda.Event()
        ready_ev.record(cur_stream)
        with _W_F16_LOCK:
            if len(_W_F16_CACHE) > 128:
                dead = [k for k, v in _W_F16_CACHE.items() if v[0]() is None]
                for k in dead:
                    _W_F16_CACHE.pop(k, None)
                if len(_W_F16_CACHE) > 128:
                    _W_F16_CACHE.clear()
            _W_F16_CACHE[key] = (_weakref.ref(base), ver, w_h, cur_stream, ready_ev)
        return w_h
