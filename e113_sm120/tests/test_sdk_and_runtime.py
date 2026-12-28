"""Self-contained CPU + SM120 GPU test suite for FieldSense E113 acceleration.

Runs cleanly with ONLY ``PYTHONPATH=.:source/src:source/orb-models`` and zero
external paths, policy TOMLs, or evaluation harnesses.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tomllib
from unittest import mock

import numpy as np
import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_silicon_atoms(n_super: int = 2, seed: int = 0, *, with_targets: bool = True):
    from ase.build import bulk

    atoms = bulk("Si", "diamond", a=5.43).repeat((n_super, n_super, n_super))
    rng = np.random.default_rng(seed)
    atoms.positions += rng.normal(0.0, 0.05, size=atoms.positions.shape)
    if with_targets:
        atoms.info["graph_targets"] = {"energy": torch.zeros(1), "stress": torch.zeros(6)}
        atoms.info["node_targets"] = {"forces": torch.zeros(len(atoms), 3)}
    return atoms


def _build_e113_model(
    phase: str,
    device: torch.device,
    *,
    blocks: int | None = None,
    node_width: int | None = None,
    edge_width: int | None = None,
    heads: int | None = None,
    latent_dim: int | None = None,
    recipe: str | None = None,
):
    from orbv3_repro.config import ModelConfig
    from orbv3_repro.models import build_supervised_model

    with (REPO_ROOT / "configs" / f"{phase}.toml").open("rb") as f:
        ms = tomllib.load(f)["model"]
    ms.update(
        reference_path=str(REPO_ROOT / "configs" / "pet-statistics.json"),
        initialization="scratch",
        backbone_checkpoint="",
        warmstart_checkpoint_sha256="",
    )
    if blocks is not None:
        ms["num_message_passing_steps"] = int(blocks)
    if node_width is not None:
        ms["pet_node_width"] = int(node_width)
    if edge_width is not None:
        ms["pet_edge_width"] = int(edge_width)
    if heads is not None:
        ms["processor_heads"] = int(heads)
    if latent_dim is not None:
        ms["latent_dim"] = int(latent_dim)
    if recipe is not None:
        ms["pet_local_sequence"] = str(recipe)
    torch.manual_seed(113)
    return build_supervised_model(
        ModelConfig(**ms), device, checkpoint_reconstruction=(phase == "c")
    ).train()


# ---------------------------------------------------------------------------
# 1. CPU-safe unit tests (no GPU required)
# ---------------------------------------------------------------------------
def test_cpu_presets_and_policies_self_contained():
    import e113_sm120

    presets = e113_sm120.list_presets()
    for expected in ("c-sm120", "c-sm120-cudagraph", "nc-bf16", "nc-bf16-all", "eval-fp32", "c-tf32"):
        assert expected in presets
        spec = e113_sm120.get_preset(expected)
        assert spec.toml_relpath is None, f"Preset {expected} must be 100% self-contained in Python"

    # Internal experiment codenames must NOT be exposed as public aliases
    from e113_sm120.presets import resolve_preset_name

    for legacy in ("c-v11", "cv11", "nc-v2", "nc-v3", "c-v1-tf32"):
        with pytest.raises(ValueError):
            resolve_preset_name(legacy)

    pol_c = e113_sm120.build_policy("c-sm120")
    assert pol_c.native_tf32 is True
    assert pol_c.c_sm120_mxfp8_wgrad_fused is True
    assert pol_c.c_sm120_csr_scatter is True
    assert pol_c.c_sm120_beta1_grad_accum is True
    assert pol_c.c_ddp_comm_dtype == "bf16"

    pol_cg = e113_sm120.build_policy("c-sm120-cudagraph")
    assert pol_cg.cuda_graph is not None and pol_cg.cuda_graph.enabled is True
    assert pol_cg.c_sm120_beta1_grad_accum is False

    pol_nc2 = e113_sm120.build_policy("nc-bf16")
    assert pol_nc2.edge_ffn_impl == "bf16_fused_gate"
    assert pol_nc2.rev_impl == "bf16"
    assert pol_nc2.attn_impl is None

    pol_nc3 = e113_sm120.build_policy("nc-bf16-all")
    assert pol_nc3.attn_impl == "bf16_full"
    assert pol_nc3.geo_impl == "bf16_fused"


def test_cpu_cli_summary_and_telemetry_no_double_count():
    import e113_sm120

    proc = subprocess.run(
        [sys.executable, "-m", "e113_sm120", "summary"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"python -m e113_sm120 summary failed: {proc.stderr}"
    assert "E113 SM120 Telemetry Summary" in proc.stdout

    # Single mocked WGrad dispatch must count total_hits == 1 (not 2)
    e113_sm120.reset_telemetry()
    e113_sm120.telemetry_mod = sys.modules["e113_sm120.telemetry"]
    e113_sm120.telemetry_mod.record_sdk_hit("sm120_wgrad")
    fake_sub = {"wgrad": {"mode": "on", "hits": 1, "fallbacks": 0, "counters": {"single": 1}}}
    with mock.patch.object(e113_sm120.telemetry_mod, "_safe_collect_subsystems", return_value=fake_sub):
        tel = e113_sm120.telemetry()
    assert tel["total_hits"] == 1, f"Expected total_hits=1 (no double-count), got {tel['total_hits']}"
    e113_sm120.reset_telemetry()


def test_cpu_device_info_and_portable_cuda_env():
    import e113_sm120
    from kernels import _cuda_env

    info = e113_sm120.device_info()
    assert Path(info["repo_root"]).resolve() == REPO_ROOT.resolve()
    assert len(info["extensions"]) == 11
    assert len(info["base_extensions"]) == 8
    assert len(info["nc_extensions"]) == 3
    assert info["base_extensions"]["c_bf16c_attn"]["cubin_path"] is not None
    flags = _cuda_env.cccl_include_flags()
    assert all(Path(f).is_dir() for f in flags if f != "-isystem")


def test_cpu_build_csr_meta_real_connectivity():
    import e113_sm120

    senders = torch.tensor([2, 0, 2, 1, 0], dtype=torch.int64)
    log_cut = torch.zeros(5, dtype=torch.float32)
    meta = e113_sm120.build_csr_meta(senders, 3, log_cut)
    assert meta.n_nodes == 3
    assert meta.n_edges == 5
    # Exact per-node degrees [2, 1, 2] => row_ptr [0, 2, 3, 5]
    assert meta.row_ptr.tolist() == [0, 2, 3, 5]
    assert sorted(meta.csr_edges.tolist()) == [0, 1, 2, 3, 4]


def test_cpu_eval_fp32_teardown_and_fast_graph_parity():
    import e113_sm120
    from e113_sm120 import eval_fp32, fast_graph
    from orb_models.forcefield.atomic_system import SystemConfig, ase_atoms_to_atom_graphs
    from orb_models.forcefield.local_recipe_processor import LocalRecipeProcessor

    # CPU-only calculator must cleanly return False without attempting to load CUDA .so
    cpu_model = _build_e113_model("c", torch.device("cpu"), blocks=2, node_width=128, edge_width=32)
    assert e113_sm120.enable_fp32_inference(cpu_model, strict=False) is False

    # Teardown on patched instance must NOT shadow future class-level LocalRecipeProcessor.forward hooks!
    tp = cpu_model.model._token_processor
    assert "forward" not in tp.__dict__
    setattr(tp, eval_fp32._ORIG_FWD_HAD_INST_ATTR, False)
    setattr(tp, eval_fp32._ORIG_FWD_ATTR, tp.forward)
    tp.forward = lambda *a, **kw: None  # simulate patched instance method
    setattr(tp, eval_fp32._PATCH_FLAG, True)
    assert eval_fp32.disable_fast_fp32_inference(cpu_model) is True
    assert "forward" not in tp.__dict__, "disable_fast_fp32_inference must delete instance forward so class hooks apply"
    assert tp.forward.__func__ is LocalRecipeProcessor.forward

    # Fast periodic graph MUST hit accelerated path (no custom targets!) & match stock bit-for-bit
    atoms = _make_silicon_atoms(n_super=2, seed=7, with_targets=False)
    cfg = SystemConfig(radius=6.0, max_num_neighbors=120)
    g_ref = ase_atoms_to_atom_graphs(atoms, cfg, system_id=113, device=torch.device("cpu"))

    # Spy on stock ase_atoms_to_atom_graphs to prove fast path actually ran (not fallback!)
    with mock.patch(
        "orb_models.forcefield.atomic_system.ase_atoms_to_atom_graphs",
        side_effect=AssertionError("build_atom_graph_fast unexpectedly fell back to stock!"),
    ):
        g_fast = e113_sm120.build_atom_graph_fast(atoms, cfg, system_id=113, device=torch.device("cpu"))
        # Ambient CPU BF16 autocast must NOT alter edge counts or vectors!
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            g_ac = e113_sm120.build_atom_graph_fast(atoms, cfg, system_id=113, device=torch.device("cpu"))

    assert g_fast.system_id is not None and g_fast.system_id.tolist() == [113]
    assert int(g_ref.n_node.sum()) == int(g_fast.n_node.sum()) == int(g_ac.n_node.sum())
    assert int(g_ref.n_edge.sum()) == int(g_fast.n_edge.sum()) == int(g_ac.n_edge.sum())

    def _edge_set(g):
        s = g.senders.tolist()
        r = g.receivers.tolist()
        sh = g.edge_features["unit_shifts"].round().to(torch.int64).tolist()
        return sorted((int(a), int(b), tuple(c)) for a, b, c in zip(s, r, sh))

    assert _edge_set(g_ref) == _edge_set(g_fast) == _edge_set(g_ac)


def test_cpu_lifecycle_disable_reinstall_and_honest_fallback():
    import e113_sm120
    from orb_models.forcefield.local_recipe_processor import LocalRecipeProcessor

    orig_lrp_fwd = LocalRecipeProcessor.forward
    try:
        r_c = e113_sm120.enable("c-tf32", verbose=False)
        assert r_c.phase == "c"
        e113_sm120.disable()
        assert e113_sm120.current_preset() is None
        assert LocalRecipeProcessor.forward is orig_lrp_fwd

        # Switching to NC after C disable must work cleanly without 'already installed for c'
        r_nc = e113_sm120.enable("nc-bf16", verbose=False)
        assert r_nc.phase == "nc"
        if not torch.cuda.is_available():
            assert r_nc.fallback_used is True
            assert r_nc.active_preset != "nc-bf16"
        e113_sm120.disable()
        assert e113_sm120.current_preset() is None
        assert LocalRecipeProcessor.forward is orig_lrp_fwd
    finally:
        e113_sm120.disable()


def test_cpu_compute_log_cutoff_gradient_parity_at_tiny_cutoff():
    from mixprec.csr_runtime import compute_log_cutoff

    c1 = torch.tensor([1e-16, 1e-15, 0.5, 1.0], dtype=torch.float32, requires_grad=True)
    c2 = c1.detach().clone().requires_grad_(True)
    # Matches stock orb_models.forcefield._pet_transformer.AttentionBlock.forward (epsilon=1e-15)
    y_stock = torch.log(torch.clamp(c1, min=1e-15))
    y_csr = compute_log_cutoff(c2)
    assert torch.allclose(y_stock, y_csr, atol=1e-6, rtol=1e-6)
    y_stock.sum().backward()
    y_csr.sum().backward()
    assert c1.grad is not None and c2.grad is not None
    assert torch.allclose(c1.grad, c2.grad, atol=1e-6, rtol=1e-6)
    # Specifically at cutoff=1e-16 (< clamp 1e-15), gradient must be 0 matching stock!
    assert float(c2.grad[0].item()) == 0.0


def test_cpu_sfr_dfr_and_sfdfr_final_macro_edge_ffn_gradients():
    import e113_sm120
    from orb_models.forcefield.atomic_system import ase_atoms_to_atom_graphs
    from orbv3_repro.training.pet_recipe import loss as pet_loss

    atoms = _make_silicon_atoms(n_super=1, seed=5)
    for recipe in ("SFR-DFR", "SFDFR"):
        ref_m = _build_e113_model("c", torch.device("cpu"), blocks=2, node_width=128, edge_width=32, recipe=recipe)
        g = ase_atoms_to_atom_graphs(atoms, ref_m.system_config, device=torch.device("cpu"))
        res_ref = pet_loss(ref_m, g)
        res_ref.loss.backward()
        ref_grads = {k: p.grad.detach().clone() for k, p in ref_m.named_parameters() if p.grad is not None}

        with e113_sm120.accelerated("c-tf32", verbose=False):
            opt_m = _build_e113_model("c", torch.device("cpu"), blocks=2, node_width=128, edge_width=32, recipe=recipe)
            g2 = ase_atoms_to_atom_graphs(atoms, opt_m.system_config, device=torch.device("cpu"))
            res_opt = pet_loss(opt_m, g2)
            res_opt.loss.backward()
            opt_grads = {k: p.grad.detach().clone() for k, p in opt_m.named_parameters() if p.grad is not None}

        assert set(ref_grads.keys()) == set(opt_grads.keys()), f"{recipe}: missing trainable grads"
        for k in ref_grads:
            assert torch.allclose(ref_grads[k], opt_grads[k], atol=1e-5, rtol=1e-4), (
                f"{recipe} grad mismatch on {k}: max={(ref_grads[k] - opt_grads[k]).abs().max().item()}"
            )


def test_cpu_honest_strict_fp32_reporting(tmp_path):
    from orbv3_repro import cli as orb_cli

    # Stock strict FP32 demo reports strict_fp32=True; mixed precision must NOT forge strict_fp32=True!
    out_mp = tmp_path / "mp_demo"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train.py"),
            "c",
            "--demo",
            "--device",
            "cpu",
            "--c-parent",
            str(tmp_path / "dummy.pt"),
            "--output-dir",
            str(out_mp),
            "--mixprec",
            "c-tf32",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    # Missing dummy.pt fails path validation (rc=2), confirming c-tf32 is accepted by CLI choices
    assert proc.returncode == 2
    assert "path does not exist" in (proc.stderr + proc.stdout)

    # Direct check: inside accelerated("c-tf32"), precision reporting must not claim strict_fp32=True
    import e113_sm120
    from mixprec.policy import Policy

    assert Policy(c_ddp_comm_dtype="bf16").is_fp32() is False
    assert Policy(c_ddp_comm_dtype="fp16").is_fp32() is False
    assert Policy().is_fp32() is True

    with e113_sm120.accelerated("c-tf32", verbose=False):
        rep = orb_cli.configure_training_precision("none")
        assert isinstance(rep, dict) and rep["strict_fp32"] is False, (
            f"Mixed-precision must report strict_fp32=False, got {rep}"
        )


def test_cpu_train_cli_phase_validation(tmp_path):
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train.py"),
            "nc",
            "--demo",
            "--output-dir",
            str(tmp_path / "e113_bad_phase_test"),
            "--mixprec",
            "c-sm120",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "not NC phase" in (proc.stderr + proc.stdout)

    proc2 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train.py"),
            "c",
            "--demo",
            "--c-parent",
            str(REPO_ROOT / "README.md"),
            "--output-dir",
            str(tmp_path / "e113_bad_anyshape_test"),
            "--any-shape",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 2
    assert "--any-shape requires --mixprec" in (proc2.stderr + proc2.stdout)


# ---------------------------------------------------------------------------
# 2. SM120 GPU live integration tests (skip cleanly on CPU-only machines)
# ---------------------------------------------------------------------------
_HAS_SM120 = False
try:
    import e113_sm120 as _e113_chk

    _HAS_SM120 = _e113_chk.is_available(min_sm=(12, 0), require_binaries=True, phase="c", exact_sm120a=True)
except Exception:
    _HAS_SM120 = False


@pytest.mark.skipif(not _HAS_SM120, reason="Requires SM120 GPU and compiled e113_sm120 extensions")
def test_gpu_c_stage_130m_sm120_step_and_telemetry():
    import e113_sm120
    from mixprec import policy as P
    from orb_models.forcefield.atomic_system import ase_atoms_to_atom_graphs
    from orbv3_repro.training.pet_recipe import loss as pet_loss

    dev = torch.device("cuda")
    atoms = _make_silicon_atoms(n_super=2, seed=11)

    # Stock FP32 reference step
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    ref_model = _build_e113_model("c", dev)
    g_ref = ase_atoms_to_atom_graphs(atoms, ref_model.system_config, device=dev)
    res_ref = pet_loss(ref_model, g_ref)
    res_ref.loss.backward()
    ref_loss = float(res_ref.loss.detach().item())
    del ref_model, g_ref, res_ref
    torch.cuda.empty_cache()

    # Accelerated c-sm120 step on identical weights & input
    e113_sm120.reset_telemetry()
    with e113_sm120.accelerated("c-sm120"):
        opt_model = _build_e113_model("c", dev)
        P.register_model(opt_model)
        g_opt = ase_atoms_to_atom_graphs(atoms, opt_model.system_config, device=dev)
        res_opt = pet_loss(opt_model, g_opt)
        assert torch.isfinite(res_opt.loss)
        res_opt.loss.backward()
        opt_loss = float(res_opt.loss.detach().item())
        grads = [p.grad for p in opt_model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        tel = e113_sm120.telemetry()
        sub = tel["subsystems"]
        for key in ("wgrad", "swiglu", "silu", "attn_proj", "attn_fwd_b1", "attn_b2", "recompute"):
            assert sub[key]["hits"] > 0, f"Expected SM120 {key} hits > 0, got {sub[key]}"
            assert sub[key]["fallbacks"] == 0, f"Unexpected {key} fallbacks: {sub[key]}"
        rel_loss = abs(opt_loss - ref_loss) / max(1e-6, abs(ref_loss))
        assert rel_loss < 5e-3, f"c-sm120 loss mismatch vs FP32: opt={opt_loss} ref={ref_loss} rel={rel_loss}"


@pytest.mark.skipif(not _HAS_SM120, reason="Requires SM120 GPU and compiled e113_sm120 extensions")
def test_gpu_c_stage_multiscale_dh64_sm120_step():
    import e113_sm120
    from mixprec import policy as P
    from orb_models.forcefield.atomic_system import ase_atoms_to_atom_graphs
    from orbv3_repro.training.pet_recipe import loss as pet_loss

    dev = torch.device("cuda")
    atoms = _make_silicon_atoms(n_super=2, seed=19)
    with e113_sm120.accelerated("c-sm120", any_shape=True):
        # Multi-scale 320M-width architecture (N=2048, E=512, H=8, Dh=64, lat=512, L=2)
        model = _build_e113_model(
            "c", dev, blocks=2, node_width=2048, edge_width=512, heads=8, latent_dim=512
        )
        P.register_model(model)
        g = ase_atoms_to_atom_graphs(atoms, model.system_config, device=dev)
        res = pet_loss(model, g)
        assert torch.isfinite(res.loss)
        res.loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(gr).all() for gr in grads)


@pytest.mark.skipif(not _HAS_SM120, reason="Requires SM120 GPU and compiled e113_sm120 extensions")
@pytest.mark.parametrize("nc_preset", ("nc-bf16", "nc-bf16-all"))
def test_gpu_nc_stage_bf16_presets(nc_preset):
    code = (
        "import tomllib, torch, numpy as np, e113_sm120\n"
        "from pathlib import Path\n"
        "from ase.build import bulk\n"
        "from mixprec import policy as P\n"
        "from orb_models.forcefield.atomic_system import ase_atoms_to_atom_graphs\n"
        "from orbv3_repro.config import ModelConfig\n"
        "from orbv3_repro.models import build_supervised_model\n"
        "from orbv3_repro.training.pet_recipe import loss as pet_loss\n"
        f"root = Path({str(REPO_ROOT)!r})\n"
        "with (root / 'configs' / 'nc.toml').open('rb') as f: ms = tomllib.load(f)['model']\n"
        "ms.update(reference_path=str(root / 'configs' / 'pet-statistics.json'), "
        "initialization='scratch', backbone_checkpoint='', warmstart_checkpoint_sha256='', "
        "num_message_passing_steps=2)\n"
        "atoms = bulk('Si', 'diamond', a=5.43).repeat((2, 2, 2))\n"
        "atoms.info['graph_targets'] = {'energy': torch.zeros(1), 'stress': torch.zeros(6)}\n"
        "atoms.info['node_targets'] = {'forces': torch.zeros(len(atoms), 3)}\n"
        f"with e113_sm120.accelerated({nc_preset!r}, phase='nc'):\n"
        "    model = build_supervised_model(ModelConfig(**ms), torch.device('cuda')).train()\n"
        "    P.register_model(model)\n"
        "    g = ase_atoms_to_atom_graphs(atoms, model.system_config, device=torch.device('cuda'))\n"
        "    res = pet_loss(model, g)\n"
        "    assert torch.isfinite(res.loss)\n"
        "    res.loss.backward()\n"
        "    grads = [p.grad for p in model.parameters() if p.grad is not None]\n"
        "    assert grads and all(torch.isfinite(gr).all() for gr in grads)\n"
        "print('NC_GPU_STEP_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0 and "NC_GPU_STEP_OK" in proc.stdout, (
        f"{nc_preset} subprocess failed: rc={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


@pytest.mark.skipif(not _HAS_SM120, reason="Requires SM120 GPU and compiled e113_sm120 extensions")
def test_gpu_c_sm120_cudagraph_capture_and_replay(tmp_path):
    # Real Trainer CUDA Graph capture + replay over 2 steps in a clean subprocess
    out_nc = tmp_path / "cg_demo_nc"
    out_c = tmp_path / "cg_demo_c"
    p_nc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train.py"),
            "nc",
            "--demo",
            "--device",
            "cuda",
            "--steps",
            "1",
            "--output-dir",
            str(out_nc),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_nc.returncode == 0, f"NC parent demo failed:\n{p_nc.stderr}\n{p_nc.stdout}"
    parent_ckpt = out_nc / "checkpoints" / "step-00000001.pt"
    assert parent_ckpt.is_file()

    p_c = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train.py"),
            "c",
            "--demo",
            "--device",
            "cuda",
            "--c-parent",
            str(parent_ckpt),
            "--steps",
            "2",
            "--mixprec",
            "c-sm120-cudagraph",
            "--output-dir",
            str(out_c),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_c.returncode == 0, f"c-sm120-cudagraph capture+replay failed:\n{p_c.stderr}\n{p_c.stdout}"


@pytest.mark.skipif(not _HAS_SM120, reason="Requires SM120 GPU and compiled e113_sm120 extensions")
def test_gpu_strict_fp32_inference_parity():
    import e113_sm120
    from orb_models.forcefield.atomic_system import ase_atoms_to_atom_graphs

    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    # Freeze parameters & eval mode so the SM120 FP32 inference fast path ACTUALLY executes!
    model = _build_e113_model("c", dev, blocks=4).eval().requires_grad_(False)
    atoms = _make_silicon_atoms(n_super=2, seed=31, with_targets=False)

    g1 = ase_atoms_to_atom_graphs(atoms, model.system_config, device=dev)
    out_ref = model.predict(g1)
    e_ref = out_ref[model.energy_name].detach().clone()
    f_ref = out_ref[model.grad_forces_name].detach().clone()
    s_ref = out_ref[model.grad_stress_name].detach().clone()

    e113_sm120.reset_telemetry()
    with e113_sm120.fast_fp32_inference(model), e113_sm120.fast_graph_context():
        assert e113_sm120.is_fast_fp32_enabled(model) is True
        g2 = ase_atoms_to_atom_graphs(atoms, model.system_config, device=dev)
        out_fast = model.predict(g2)
        e_fast = out_fast[model.energy_name].detach().clone()
        f_fast = out_fast[model.grad_forces_name].detach().clone()
        s_fast = out_fast[model.grad_stress_name].detach().clone()

    assert e113_sm120.is_fast_fp32_enabled(model) is False
    assert e113_sm120.telemetry()["sdk_ops"]["hits"].get("eval_fp32", 0) > 0, (
        "Expected accelerated eval_fp32 fast path to execute (hit count == 0!)"
    )
    assert (e_fast - e_ref).abs().max().item() / len(atoms) < 2e-5
    assert (f_fast - f_ref).abs().max().item() < 2e-5
    assert (s_fast - s_ref).abs().max().item() < 2e-5
