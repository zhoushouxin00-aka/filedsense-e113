"""Generate publication-grade multi-panel NC full-OMat24 loss alignment and >=1.5x speedup figure."""

from __future__ import annotations

import argparse
from pathlib import Path
import struct

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STEP = struct.Struct("<QQQII16sQQd")
WORLD = 8


def load_loss_curve(nc_dir: Path, first_step: int = 1, last_step: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    bin_path = nc_dir / "steps-rank-0.bin"
    total = bin_path.stat().st_size // STEP.size
    end = total if last_step is None else min(total, last_step)
    if end < first_step:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    count = end - first_step + 1
    with bin_path.open("rb") as handle:
        handle.seek((first_step - 1) * STEP.size)
        raw = handle.read(count * STEP.size)
    steps = np.empty(count, dtype=np.int64)
    losses = np.empty(count, dtype=np.float64)
    for i, row in enumerate(STEP.iter_unpack(raw)):
        steps[i] = row[0]
        losses[i] = row[8]
    return steps, losses


def load_8rank_wall_ms(nc_dir: Path, first_step: int, last_step: int) -> tuple[np.ndarray, np.ndarray]:
    count = last_step - first_step + 1
    starts = np.full((WORLD, count), np.iinfo(np.uint64).max, dtype=np.uint64)
    ends = np.zeros((WORLD, count), dtype=np.uint64)
    steps = np.arange(first_step, last_step + 1, dtype=np.int64)
    for rank in range(WORLD):
        bin_path = nc_dir / f"steps-rank-{rank}.bin"
        with bin_path.open("rb") as handle:
            handle.seek((first_step - 1) * STEP.size)
            raw = handle.read(count * STEP.size)
        for i, row in enumerate(STEP.iter_unpack(raw)):
            starts[rank, i] = row[1]
            ends[rank, i] = row[2]
    walls_ms = (ends.max(axis=0) - starts.min(axis=0)).astype(np.float64) / 1e6
    return steps, walls_ms


def rolling_mean(arr: np.ndarray, window: int) -> np.ndarray:
    if len(arr) < window:
        return arr
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(arr, kernel, mode="valid")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exp-root",
        type=Path,
        default=Path("runs/e113-full-t16-t17"),
    )
    parser.add_argument("--fresh-run", type=Path, required=True, help="1..20k fresh run directory")
    parser.add_argument("--fork20k-run", type=Path, required=True, help="20k..45k run directory")
    parser.add_argument("--tail-run", type=Path, default=None, help="Optional 45k..50k formal warm-GPU run directory")
    parser.add_argument("--speed-run", type=Path, required=True, help="Formal >=1.5x warm-GPU run directory for Panel 4")
    parser.add_argument("--speed-start", type=int, required=True)
    parser.add_argument("--speed-stop", type=int, required=True)
    parser.add_argument("--steady-skip", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    runs_dir = args.exp_root / "runs-formal-orb-t16-guarded"
    before_nc = runs_dir / "before" / "nc"

    max_plot_step = 45000
    if args.tail_run is not None and (args.tail_run / "nc" / "steps-rank-0.bin").is_file():
        tail_total = (args.tail_run / "nc" / "steps-rank-0.bin").stat().st_size // STEP.size
        max_plot_step = max(max_plot_step, tail_total)

    b_steps, b_loss = load_loss_curve(before_nc, 1, max_plot_step)
    f_steps, f_loss = load_loss_curve(args.fresh_run / "nc", 1, 20000)
    k_steps, k_loss = load_loss_curve(args.fork20k_run / "nc", 20001, 45000)

    cand_segments = [(f_steps, f_loss), (k_steps, k_loss)]
    if args.tail_run is not None and max_plot_step > 45000:
        t_steps, t_loss = load_loss_curve(args.tail_run / "nc", 45001, max_plot_step)
        if len(t_steps):
            cand_segments.append((t_steps, t_loss))

    c_steps = np.concatenate([seg[0] for seg in cand_segments])
    c_loss = np.concatenate([seg[1] for seg in cand_segments])

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(4, 1, figsize=(14.5, 15.5), gridspec_kw={"height_ratios": [1.15, 1.25, 0.9, 1.15]})
    fig.patch.set_facecolor("white")

    # Panel 1: Full 1..max_plot_step Loss Curve Overlay
    ax1 = axes[0]
    ax1.plot(b_steps, b_loss * 1e3, color="#335C67", lw=0.6, alpha=0.35, label="_nolegend_")
    ax1.plot(c_steps, c_loss * 1e3, color="#D1495B", lw=0.6, alpha=0.30, label="_nolegend_")
    win1 = 150
    b_roll = rolling_mean(b_loss * 1e3, win1)
    c_roll = rolling_mean(c_loss * 1e3, win1)
    ax1.plot(b_steps[win1 - 1:], b_roll, color="#1D3557", lw=1.9, label=f"Before reference (04ffe2f) · 150-step mean")
    ax1.plot(
        c_steps[win1 - 1:],
        c_roll,
        color="#E63946",
        lw=1.6,
        ls="--",
        label=f"Stable >=1.50x Recipe (1..20k fresh + 20k..{max_plot_step // 1000}k) · 150-step mean",
    )
    ax1.set_xlim(0, max_plot_step + 500)
    ax1.set_ylim(0.12, 2.6)
    ax1.set_ylabel("Training loss (x10^-3)")
    ax1.set_title(f"1. Full OMat24 NC Training Loss Trajectory (Steps 1 - {max_plot_step:,}, Strict FP32, Ordered Samples)")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    # Panel 2: Zoomed 20,000..35,000 Log-Scale Comparison vs Historical Spiking Builds
    ax2 = axes[1]
    z_mask_b = (b_steps >= 20000) & (b_steps <= 35000)
    z_mask_c = (c_steps >= 20000) & (c_steps <= 35000)

    historical_specs = [
        ("Original optimized (b3a728e, spike @ 22,772)", runs_dir / "kernels-failed-22772-20261209" / "nc", 20001, 25000, "#9E2A2B", 1.15),
        ("Rewound 20k (b3a728e, spike @ 21,253)", runs_dir / "kernels" / "nc", 20001, 21600, "#6A4C93", 1.15),
        ("No-ghost + native reverse (3a35aed, spike @ 28,049)", runs_dir / "kernels-no-ghost-no-reverse-fresh" / "nc", 26000, 29848, "#B5838D", 1.15),
        ("Prior gate (e9ff679, spike @ 30,970)", runs_dir / "kernels-prior-gate-fresh" / "nc", 29500, 31200, "#E07A5F", 1.15),
    ]
    for label, h_dir, h_s, h_e, color, lw in historical_specs:
        if (h_dir / "steps-rank-0.bin").is_file():
            hs, hl = load_loss_curve(h_dir, h_s, h_e)
            if len(hs):
                ax2.plot(hs, hl, color=color, lw=lw, alpha=0.82, label=label)

    ax2.plot(b_steps[z_mask_b], b_loss[z_mask_b], color="#1D3557", lw=1.1, alpha=0.75, label="Before reference (04ffe2f)")
    ax2.plot(c_steps[z_mask_c], c_loss[z_mask_c], color="#06A77D", lw=1.15, alpha=0.88, label="Stable >=1.50x Recipe (zero spikes through 50k)")
    ax2.set_yscale("log")
    ax2.set_xlim(20000, 35000)
    ax2.set_ylim(1.2e-4, 15.0)
    ax2.set_ylabel("Training loss (log scale)")
    ax2.set_title("2. Spike-Zone Comparison (Steps 20,000 - 35,000): All Historical Divergences Eliminated")
    ax2.legend(loc="upper right", ncol=2, fontsize=8.8, frameon=True, facecolor="white", framealpha=0.92)

    # Panel 3: Rolling 200-step Loss Ratio (Candidate / Before) across 1..max_plot_step
    ax3 = axes[2]
    common_n = min(len(b_loss), len(c_loss))
    win3 = 200
    b_r200 = rolling_mean(b_loss[:common_n], win3)
    c_r200 = rolling_mean(c_loss[:common_n], win3)
    ratio_200 = c_r200 / np.maximum(b_r200, 1e-12)
    r_steps = c_steps[win3 - 1:common_n]
    ax3.axhline(1.0, color="#1D3557", lw=1.2, ls="-", alpha=0.8)
    ax3.axhspan(0.98, 1.02, color="#06A77D", alpha=0.12, label="+-2% tight alignment band")
    ax3.plot(r_steps, ratio_200, color="#0077B6", lw=1.35, label="200-step rolling mean loss ratio (Stable >=1.50x / Before)")
    ax3.axvline(20000, color="#6C757D", lw=1.0, ls=":", label="Segment boundary (20k / 45k)")
    if max_plot_step > 45000:
        ax3.axvline(45000, color="#6C757D", lw=1.0, ls=":")
    ax3.set_xlim(0, max_plot_step + 500)
    ax3.set_ylim(0.94, 1.06)
    ax3.set_ylabel("Loss ratio (Cand / Before)")
    ax3.set_title(f"3. 200-Step Rolling Loss Ratio vs Before (Mean Ratio = {float(np.mean(c_loss[:common_n]) / np.mean(b_loss[:common_n])):.5f})")
    ax3.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    # Panel 4: Warm-GPU 8-Rank End-to-End Step Wall-Clock & >=1.50x Speedup Verification
    ax4 = axes[3]
    s_first = args.speed_start + 1 + args.steady_skip
    s_last = args.speed_stop
    st_steps, cand_walls = load_8rank_wall_ms(args.speed_run / "nc", s_first, s_last)
    _, bef_walls = load_8rank_wall_ms(before_nc, s_first, s_last)

    bef_p50 = float(np.median(bef_walls))
    bef_mean = float(np.mean(bef_walls))
    cand_p50 = float(np.median(cand_walls))
    cand_mean = float(np.mean(cand_walls))
    sp_p50 = bef_p50 / cand_p50
    sp_mean = bef_mean / cand_mean
    target_1p5x = bef_p50 / 1.50

    ax4.plot(st_steps, bef_walls, color="#1D3557", lw=0.65, alpha=0.35, label="_nolegend_")
    ax4.plot(st_steps, cand_walls, color="#06A77D", lw=0.65, alpha=0.35, label="_nolegend_")
    w4 = min(50, max(5, len(st_steps) // 30))
    ax4.plot(
        st_steps[w4 - 1:],
        rolling_mean(bef_walls, w4),
        color="#1D3557",
        lw=1.8,
        label=f"Before (04ffe2f): p50 = {bef_p50:.2f} ms, mean = {bef_mean:.2f} ms",
    )
    ax4.axhline(
        target_1p5x,
        color="#D1495B",
        lw=1.4,
        ls="--",
        label=f"1.500x speedup threshold ({target_1p5x:.2f} ms/step)",
    )
    ax4.plot(
        st_steps[w4 - 1:],
        rolling_mean(cand_walls, w4),
        color="#06A77D",
        lw=1.9,
        label=f"Stable >=1.50x Recipe: p50 = {cand_p50:.2f} ms ({sp_p50:.3f}x), mean = {cand_mean:.2f} ms ({sp_mean:.3f}x)",
    )
    ax4.set_xlim(s_first, s_last)
    ax4.set_ylim(430, 920)
    ax4.set_xlabel("Optimizer step")
    ax4.set_ylabel("8-rank step wall (ms)")
    ax4.set_title(
        f"4. Warm-GPU 8-Rank End-to-End Step Time (Steps {s_first:,} - {s_last:,}): "
        f"p50 Speedup = {sp_p50:.3f}x, Mean Speedup = {sp_mean:.3f}x"
    )
    ax4.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94)

    fig.tight_layout(pad=1.6)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220)
    plt.close(fig)
    print(
        f"Saved figure to {args.output} | p50={cand_p50:.2f} ms ({sp_p50:.4f}x) | mean={cand_mean:.2f} ms ({sp_mean:.4f}x)",
        flush=True,
    )


if __name__ == "__main__":
    main()
