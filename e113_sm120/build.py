"""1-command parallel builder for all SM120a CUDA/PTX extensions + cuobjdump 0-spill audit."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Sequence

from .device import BASE_C_EXTENSIONS, ExtensionSpec, NC_EXTENSIONS, SM120_EXTENSIONS, repo_root

_FUNC_RE = re.compile(r"^\s*Function\s+(\S+):\s*$")
_RES_RE = re.compile(
    r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)"
)
_PTXAS_SPILL_RE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
)


def _find_cuobjdump() -> str | None:
    from kernels._cuda_env import find_cuobjdump

    return find_cuobjdump()


# Legacy sm_120 NVRTC streaming fallback kernels allowlisted with bounded stack (LOCAL==0).
# All 457 sm_120a core + eval kernels are strictly STACK==0, LOCAL==0 (not in this table).
_KNOWN_BOUNDED_STACK_ALLOWLIST: dict[str, int] = {
    "c_attn_b1_b2_stream_pass1_bf16_kernel": 8,
    "c_attn_b2_stream_stage1_bf16_kernel": 24,
    "c_attn_b2_stream_stage1_f32g_kernel": 48,
    "c_attn_b2_stream_stage1_bf16g_kernel": 48,
    "c_attn_b1_b2_stream_pass1_f32out_kernel": 8,
    "c_attn_b1_b2_stream_pass1_bf16out_kernel": 8,
    "nc_attn_fwd_small_bf16io_w32": 24,
    "nc_attn_b1_stream_pass1_bf16io": 32,
    "nc_attn_b1_stream_pass2_bf16io": 8,
}

def audit_cubin_zero_spill(cubin_path: str | Path, *, strict: bool = False) -> dict[str, Any]:
    """Inspect a compiled .cubin via cuobjdump --dump-resource-usage and verify STACK==0 & LOCAL==0."""
    cubin = Path(cubin_path)
    if not cubin.is_file():
        raise FileNotFoundError(f"CUBIN not found for spill audit: {cubin}")
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        raise FileNotFoundError("Could not locate cuobjdump in /usr/local/cuda/bin")

    out = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(cubin)], text=True)
    kernels: list[dict[str, Any]] = []
    violations: list[str] = []
    cur_fn: str | None = None
    for line in out.splitlines():
        m_fn = _FUNC_RE.match(line)
        if m_fn:
            cur_fn = m_fn.group(1)
            continue
        m_res = _RES_RE.search(line)
        if m_res and cur_fn is not None:
            reg, stack, shared, local = (int(m_res.group(i)) for i in range(1, 5))
            kernels.append({
                "name": cur_fn,
                "reg": reg,
                "stack": stack,
                "shared": shared,
                "local": local,
            })
            max_allowed = 0 if strict else _KNOWN_BOUNDED_STACK_ALLOWLIST.get(cur_fn, 0)
            if local != 0 or stack > max_allowed:
                violations.append(f"{cur_fn} (STACK={stack}, LOCAL={local}, REG={reg})")
            cur_fn = None

    if len(kernels) == 0:
        violations.append(f"no functions inspected in {cubin.name}")

    max_stack = max((k["stack"] for k in kernels), default=0)
    max_local = max((k["local"] for k in kernels), default=0)
    bounded_stack_kernels = [k["name"] for k in kernels if k["stack"] > 0 and k["name"] in _KNOWN_BOUNDED_STACK_ALLOWLIST]
    return {
        "cubin_path": str(cubin),
        "n_kernels": len(kernels),
        "max_reg": max((k["reg"] for k in kernels), default=0),
        "max_stack": max_stack,
        "max_local": max_local,
        "bounded_stack_kernels": bounded_stack_kernels,
        "strict_zero_spill": len(kernels) > 0 and max_stack == 0 and max_local == 0,
        "zero_spill_ok": len(kernels) > 0 and len(violations) == 0,
        "violations": violations,
        "kernels": kernels,
    }


def _parse_ptxas_spills(log_text: str) -> list[str]:
    violations: list[str] = []
    for m in _PTXAS_SPILL_RE.finditer(log_text):
        stack, stores, loads = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if stack != 0 or stores != 0 or loads != 0:
            violations.append(f"stack={stack}B spill_stores={stores}B spill_loads={loads}B")
    return violations


def _build_one(spec: ExtensionSpec, root: Path, verify_zero_spill: bool, strict_zero_spill: bool = False) -> dict[str, Any]:
    ext_dir = root / spec.rel_dir
    build_py = ext_dir / "build.py"
    if not build_py.is_file():
        raise FileNotFoundError(f"Missing build script: {build_py}")

    t0 = time.perf_counter()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""  # Pure CPU nvcc/g++ build — never touches GPU
    env["TORCH_CUDA_ARCH_LIST"] = "12.0"  # Single-arch SM120a target for both nvcc & NVRTC
    if not verify_zero_spill:
        env["E113_SKIP_SPILL_AUDIT"] = "1"
    proc = subprocess.run(
        [sys.executable, str(build_py)],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - t0
    combined_log = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        tail = "\n".join(combined_log.splitlines()[-30:])
        raise RuntimeError(
            f"Build failed for {spec.key} ({build_py}) rc={proc.returncode}:\n{tail}"
        )

    so_path = ext_dir / spec.so_name
    if not so_path.is_file():
        raise RuntimeError(f"Build for {spec.key} exited 0 but did not produce {so_path}")

    cubin_audit: dict[str, Any] | None = None
    ptxas_violations = _parse_ptxas_spills(combined_log) if verify_zero_spill else []
    if verify_zero_spill and spec.cubin_rel is not None:
        cubin_path = ext_dir / spec.cubin_rel
        if cubin_path.is_file():
            cubin_audit = audit_cubin_zero_spill(cubin_path, strict=strict_zero_spill)
        else:
            raise RuntimeError(f"Expected CUBIN {cubin_path} missing after build of {spec.key}")

    if not verify_zero_spill:
        zero_spill_ok: bool | None = None
    elif cubin_audit is not None:
        zero_spill_ok = bool(cubin_audit["zero_spill_ok"])
    else:
        zero_spill_ok = (len(ptxas_violations) == 0)
    if verify_zero_spill and not zero_spill_ok:
        details = []
        if cubin_audit and cubin_audit["violations"]:
            details.extend(cubin_audit["violations"])
        if ptxas_violations:
            details.extend(ptxas_violations)
        raise RuntimeError(
            f"Zero-spill audit FAILED for {spec.key}: " + "; ".join(details)
        )

    return {
        "key": spec.key,
        "status": "ok",
        "elapsed_s": round(elapsed, 2),
        "so_path": str(so_path),
        "so_bytes": so_path.stat().st_size,
        "n_kernels": cubin_audit["n_kernels"] if cubin_audit else 0,
        "max_reg": cubin_audit["max_reg"] if cubin_audit else 0,
        "max_stack": cubin_audit["max_stack"] if cubin_audit else 0,
        "max_local": cubin_audit["max_local"] if cubin_audit else 0,
        "bounded_stack_kernels": cubin_audit["bounded_stack_kernels"] if cubin_audit else [],
        "strict_zero_spill": cubin_audit["strict_zero_spill"] if cubin_audit else zero_spill_ok,
        "zero_spill_ok": zero_spill_ok,
        "audit_skipped": not verify_zero_spill,
    }


def build_all(
    jobs: int = 4,
    verify_zero_spill: bool = True,
    *,
    strict_zero_spill: bool = False,
    targets: Sequence[str] | None = None,
    include_base: bool = True,
    include_nc: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Build all SM120a, C-stage foundation, and NC-stage CUDA/PTX extensions in parallel."""
    root = repo_root()
    pool: list[ExtensionSpec] = [
        s for s in SM120_EXTENSIONS if (not s.optional) or (root / s.rel_dir).is_dir()
    ]
    if include_base:
        pool.extend(
            s for s in BASE_C_EXTENSIONS if (not s.optional) or (root / s.rel_dir).is_dir()
        )
    if include_nc:
        pool.extend(
            s for s in NC_EXTENSIONS if (not s.optional) or (root / s.rel_dir).is_dir()
        )

    if targets is not None:
        by_key = {s.key: s for s in SM120_EXTENSIONS + BASE_C_EXTENSIONS + NC_EXTENSIONS}
        selected: list[ExtensionSpec] = []
        for t in targets:
            if t not in by_key:
                raise ValueError(f"Unknown build target {t!r}; valid keys: {sorted(by_key.keys())}")
            selected.append(by_key[t])
        pool = selected

    jobs = max(1, int(jobs))
    t_start = time.perf_counter()
    results: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}

    if verbose:
        print(
            f"[e113_sm120.build] Building {len(pool)} extension(s) with jobs={jobs} "
            f"(verify_zero_spill={verify_zero_spill})...",
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=jobs) as ex:
        fut_map = {ex.submit(_build_one, spec, root, verify_zero_spill, strict_zero_spill): spec for spec in pool}
        for fut in as_completed(fut_map):
            spec = fut_map[fut]
            try:
                res = fut.result()
                results[spec.key] = res
                if verbose:
                    n_bs = len(res.get("bounded_stack_kernels") or [])
                    audit_tag = (
                        "audit=skipped"
                        if res["audit_skipped"]
                        else (f"strict_0spill=True" if res.get("strict_zero_spill") else f"bounded_stack={n_bs}")
                    )
                    print(
                        f"  [PASS] {spec.key:<14} {res['elapsed_s']:5.1f}s  "
                        f"kernels={res['n_kernels']:<3d} max_reg={res['max_reg']:<3d} "
                        f"stack={res['max_stack']} local={res['max_local']} "
                        f"{audit_tag}",
                        flush=True,
                    )
            except Exception as exc:
                errors[spec.key] = str(exc)
                if verbose:
                    print(f"  [FAIL] {spec.key:<14} {exc}", flush=True)

    total_s = round(time.perf_counter() - t_start, 2)
    if errors:
        summary_err = "\n".join(f"  - {k}: {v}" for k, v in errors.items())
        raise RuntimeError(f"e113_sm120.build_all failed for {len(errors)} extension(s):\n{summary_err}")

    ordered = {s.key: results[s.key] for s in pool if s.key in results}
    if verbose:
        if verify_zero_spill:
            tot_k = sum(int(r["n_kernels"]) for r in ordered.values())
            tot_bs = sum(len(r.get("bounded_stack_kernels") or []) for r in ordered.values())
            max_s = max((int(r["max_stack"]) for r in ordered.values()), default=0)
            max_l = max((int(r["max_local"]) for r in ordered.values()), default=0)
            print(
                f"[e113_sm120.build] All {len(ordered)} extension(s) built & audited in {total_s:.2f}s "
                f"(functions={tot_k}, strict_0spill={tot_k - tot_bs}, "
                f"allowlisted_bounded_stack={tot_bs}, max_stack={max_s}B, max_local={max_l}B).",
                flush=True,
            )
        else:
            print(
                f"[e113_sm120.build] All {len(ordered)} extension(s) built in {total_s:.2f}s "
                "(cuobjdump spill audit skipped via --no-verify-spill).",
                flush=True,
            )
    return {
        "total_elapsed_s": total_s,
        "jobs": jobs,
        "verify_zero_spill": verify_zero_spill,
        "extensions": ordered,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build all E113 SM120a/C/NC CUDA/PTX extensions.")
    parser.add_argument("-j", "--jobs", type=int, default=4, help="Parallel build workers (default: 4)")
    parser.add_argument("--no-verify-spill", action="store_true", help="Skip cuobjdump 0-spill audit")
    parser.add_argument("--sm120-only", action="store_true", help="Build only the SM120a core/eval extensions")
    parser.add_argument("--include-base", action="store_true", help="Compatibility flag (base extensions build by default)")
    parser.add_argument("--targets", nargs="*", default=None, help="Specific extension keys to build")
    args = parser.parse_args(argv)
    build_all(
        jobs=args.jobs,
        verify_zero_spill=not args.no_verify_spill,
        targets=args.targets,
        include_base=not args.sm120_only,
        include_nc=not args.sm120_only,
        verbose=True,
    )


if __name__ == "__main__":
    main()
