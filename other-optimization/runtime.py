"""Install only the local optimizations explicitly selected for this capture."""

from functools import wraps
import os
from pathlib import Path


def use_calling_thread_for_autograd(trainer_module):
    import torch

    original_step = trainer_module.Trainer._train_step

    @wraps(original_step)
    def train_step(self, *args, **kwargs):
        with torch.autograd.set_multithreading_enabled(False):
            return original_step(self, *args, **kwargs)

    trainer_module.Trainer._train_step = train_step


def install(trainer_module):
    experiment = os.environ.get("E113_OTHER_EXPERIMENT", "stock")
    modes = set(os.environ.get("FIELDSENSE_E113_KERNEL_MODE", "").split("+"))
    experiment = experiment.removesuffix("-local-nccl-logs")
    gc_trace = experiment.endswith("-gc-trace")
    experiment = experiment.removesuffix("-gc-trace")
    gc_freeze = experiment.endswith("-gc-freeze")
    experiment = experiment.removesuffix("-gc-freeze")
    async_allocator = experiment == "async-allocator" or experiment.endswith("-async-allocator")
    experiment = experiment.removesuffix("-async-allocator")
    shared_compute_stream = experiment.endswith("-shared-compute-stream")
    experiment = experiment.removesuffix("-shared-compute-stream")
    batch_normalizer_readback = experiment.endswith("-batch-normalizer-readback")
    experiment = experiment.removesuffix("-batch-normalizer-readback")
    lease_bucket_outputs = experiment.endswith("-lease-bucket-outputs")
    experiment = experiment.removesuffix("-lease-bucket-outputs")
    release_wave_one = experiment.endswith("-release-wave-one")
    experiment = experiment.removesuffix("-release-wave-one")
    detached_metrics = experiment.endswith("-detached-metrics")
    experiment = experiment.removesuffix("-detached-metrics")
    exact_geometry = experiment.endswith("-exact-geometry")
    experiment = experiment.removesuffix("-exact-geometry")
    exact_reverse_norm = experiment.endswith("-exact-reverse-norm")
    experiment = experiment.removesuffix("-exact-reverse-norm")
    wave_prefix = experiment.endswith("-wave-prefix")
    experiment = experiment.removesuffix("-wave-prefix")
    nc_async_checks = experiment.endswith("-nc-async-checks")
    experiment = experiment.removesuffix("-nc-async-checks")
    single_metric = experiment.endswith("-single-metric")
    experiment = experiment.removesuffix("-single-metric")
    topology_mode = None
    for mode in ("nodes", "counts", "reverse"):
        suffix = f"-worker-topology-{mode}"
        if experiment.endswith(suffix):
            topology_mode = mode
            experiment = experiment.removesuffix(suffix)
            break
    fused_update = experiment.endswith("-fused-update")
    experiment = experiment.removesuffix("-fused-update")
    worker_layout_override = experiment.endswith("-worker-layout")
    experiment = experiment.removesuffix("-worker-layout")
    nc_fast_experiments = {
        "typed-norm-metric-parallel-buckets-bounded-clip-update-stream-host-counts",
        "layout-norm-metric-parallel-buckets-bounded-clip-update-stream-host-counts",
    }
    new_c_experiments = {"layout-norm-metric-parallel-pointwise", "layout-norm-metric-softmax",
                         "layout-norm-metric-reverse-norm", "layout-norm-metric-parallel-reverse-norm",
                         "layout-norm-metric-parallel-heads", "layout-norm-metric-parallel-buckets",
                         "layout-norm-metric-parallel-buckets-update-stream",
                         "layout-norm-metric-parallel-buckets-balanced-update-stream",
                         "layout-norm-metric-parallel-buckets-update-stream-matrix-exp",
                         "layout-norm-metric-parallel-buckets-update-stream-bounded-clip",
                         "layout-norm-metric-parallel-buckets-update-stream-bounded-clip-host-counts",
                         "layout-norm-metric-parallel-buckets-balanced-update-stream-bounded-clip-host-counts",
                         "layout-norm-metric-parallel-buckets-update-stream-single-metric"}
    supported = {"stock", "h2d", "targets", "input", "defer-grad-metric", "input-grad",
                 "engine", "typed-norm", "typed-norm-defer", "static-layout", "async-allocator", "threads1",
                 "pin-autograd", "select-exact", "metric-sync", "typed-norm-metric", "layout-norm-metric",
                 "typed-norm-metric-threads1", "check-readback", "norm-graph", "typed-norm-forward",
                 "layout-norm-forward", "typed-norm-reuse", "layout-norm-reuse", "slice-exact",
                 "worker-layout-norm", "worker-layout-norm-reuse", "typed-norm-local-labels",
                 "typed-norm-clip-proof", "typed-norm-parallel-pointwise",
                 "worker-layout-norm-parallel-pointwise", "typed-norm-parallel-buckets",
                 "typed-norm-parallel-buckets-bounded-clip",
                 "typed-norm-parallel-buckets-bounded-clip-host-counts",
                 "typed-norm-parallel-buckets-bounded-clip-update-stream",
                 "typed-norm-parallel-buckets-bounded-clip-update-stream-host-counts"} | new_c_experiments | nc_fast_experiments
    if experiment not in supported:
        raise ValueError(f"Unknown local optimization {experiment!r}")
    conservative_override = (wave_prefix or exact_geometry or exact_reverse_norm or detached_metrics or release_wave_one
                             or batch_normalizer_readback)
    if conservative_override and experiment not in new_c_experiments:
        raise ValueError("The selected override requires a conservative experiment")
    if async_allocator:
        import torch

        backend = torch.cuda.get_allocator_backend()
        if backend != "cudaMallocAsync":
            raise RuntimeError(f"Expected cudaMallocAsync, got {backend}")
        print(f"E113_ASYNC_ALLOCATOR rank={os.environ.get('RANK', '0')} backend={backend}", flush=True)
    compute_lanes = {} if shared_compute_stream else None
    if (shared_compute_stream or lease_bucket_outputs) and "-parallel-buckets" not in experiment:
        raise ValueError("The selected stream override requires parallel attention buckets")
    if shared_compute_stream:
        import atexit

        owner = os.getpid()

        @atexit.register
        def report_compute_lanes():
            if os.getpid() == owner:
                rank = os.environ.get("RANK", "0")
                print(f"E113_SHARED_COMPUTE_STREAM rank={rank} lanes={len(compute_lanes)}", flush=True)
    worker_layout_enabled = worker_layout_override or experiment in {
        "worker-layout-norm", "worker-layout-norm-reuse", "worker-layout-norm-parallel-pointwise"
    }
    main_layout_enabled = experiment in {
        "static-layout", "layout-norm-metric", "layout-norm-forward", "layout-norm-reuse",
        "layout-norm-metric-parallel-buckets-bounded-clip-update-stream-host-counts",
    } | new_c_experiments
    if experiment in {"h2d", "targets", "input", "input-grad"}:
        from input_overhead import install as input_overhead

        input_overhead(trainer_module, nonblocking_h2d=experiment != "targets",
                       batched_target_checks=experiment != "h2d")
    if experiment in {"typed-norm", "typed-norm-defer", "typed-norm-metric", "layout-norm-metric",
                      "typed-norm-metric-threads1", "typed-norm-forward", "layout-norm-forward",
                      "typed-norm-reuse", "layout-norm-reuse", "worker-layout-norm",
                      "worker-layout-norm-reuse", "typed-norm-local-labels", "typed-norm-clip-proof",
                      "typed-norm-parallel-pointwise", "worker-layout-norm-parallel-pointwise",
                      "typed-norm-parallel-buckets", "typed-norm-parallel-buckets-bounded-clip",
                      "typed-norm-parallel-buckets-bounded-clip-host-counts",
                      "typed-norm-parallel-buckets-bounded-clip-update-stream",
                      "typed-norm-parallel-buckets-bounded-clip-update-stream-host-counts"} | new_c_experiments | nc_fast_experiments:
        from typed_gradient_norm import install as typed_gradient_norm

        typed_gradient_norm()
    if experiment == "norm-graph":
        from captured_gradient_metrics import install as captured_gradient_metrics

        captured_gradient_metrics()
    if experiment in {"defer-grad-metric", "input-grad", "typed-norm-defer"}:
        if os.environ.get("E113_SHARED_GRADIENT_NORM") != "1":
            raise ValueError("This experiment requires the current shared gradient diagnostics")
        from deferred_gradient_metric import install as deferred_gradient_metric

        deferred_gradient_metric(trainer_module)
    if experiment == "engine":
        use_calling_thread_for_autograd(trainer_module)
    if experiment == "pin-autograd":
        from autograd_affinity import install as autograd_affinity

        autograd_affinity(trainer_module)
    if experiment == "select-exact":
        from select_backward_exact import load_prebuilt

        load_prebuilt(Path(__file__).parent / "build-select-v211" / "e113_select_backward_exact.so")
    if experiment == "slice-exact":
        from slice_backward_exact import load_prebuilt

        load_prebuilt(Path(__file__).parent / "build-slice-v211" / "e113_slice_backward_exact.so")
    unpadded_nc = os.environ.get("E113_NC_TRY_UNPADDED_ATTENTION") == "1"
    unpadded_c = os.environ.get("E113_TRY_C_UNPADDED_ATTENTION") == "1"
    is_direct_arch = experiment.startswith("typed-norm-") or experiment in nc_fast_experiments
    unpadded_attention = (unpadded_nc and is_direct_arch) or (unpadded_c and not is_direct_arch)
    unpadded_active = None
    if unpadded_attention:
        from contextvars import ContextVar
        from unpadded_csr_layout import install as install_unpadded_csr

        unpadded_active = ContextVar("e113_unpadded_attention_active", default=False)
        install_unpadded_csr(trainer_module, active_var=unpadded_active, use_worker_loader=worker_layout_enabled)
    else:
        if main_layout_enabled and not worker_layout_enabled:
            from static_layout import install as static_layout

            static_layout(trainer_module)
        if worker_layout_enabled:
            from worker_layout import install as worker_layout

            worker_layout(trainer_module)
    if topology_mode is not None:
        from worker_topology import install as worker_topology

        worker_topology(trainer_module, mode=topology_mode)
    if experiment in {"metric-sync", "typed-norm-metric", "layout-norm-metric", "typed-norm-metric-threads1"} | new_c_experiments | nc_fast_experiments:
        from metric_sync import install as metric_sync

        metric_sync(trainer_module)
    if experiment in {"typed-norm-forward", "layout-norm-forward"}:
        from forward_readback import install as forward_readback

        forward_readback(trainer_module)
    if experiment in {"typed-norm-reuse", "layout-norm-reuse", "worker-layout-norm-reuse"}:
        from reuse_unclipped_norm import install as reuse_unclipped_norm

        reuse_unclipped_norm(trainer_module, host_counts=experiment == "worker-layout-norm-reuse")
    if experiment == "typed-norm-local-labels":
        from local_label_checks import install as local_label_checks

        local_label_checks(trainer_module)
    if experiment == "typed-norm-clip-proof":
        from clip_diagnostics import install as clip_diagnostics

        clip_diagnostics(trainer_module)
    if experiment in {"typed-norm-parallel-pointwise", "worker-layout-norm-parallel-pointwise",
                      "typed-norm-parallel-buckets", "typed-norm-parallel-buckets-bounded-clip",
                      "typed-norm-parallel-buckets-bounded-clip-host-counts",
                      "typed-norm-parallel-buckets-bounded-clip-update-stream",
                      "typed-norm-parallel-buckets-bounded-clip-update-stream-host-counts",
                      "layout-norm-metric-parallel-pointwise", "layout-norm-metric-parallel-reverse-norm",
                      "layout-norm-metric-parallel-heads", "layout-norm-metric-parallel-buckets",
                      "layout-norm-metric-parallel-buckets-update-stream",
                      "layout-norm-metric-parallel-buckets-balanced-update-stream",
                      "layout-norm-metric-parallel-buckets-update-stream-matrix-exp",
                      "layout-norm-metric-parallel-buckets-update-stream-bounded-clip",
                      "layout-norm-metric-parallel-buckets-update-stream-bounded-clip-host-counts",
                      "layout-norm-metric-parallel-buckets-balanced-update-stream-bounded-clip-host-counts",
                      "layout-norm-metric-parallel-buckets-update-stream-single-metric"} | nc_fast_experiments:
        from parallel_pointwise import install as parallel_pointwise

        edge_override = None
        node_override = None
        pair_override = None
        if os.environ.get("E113_NC_TRY_FFN_RMS_RESIDUAL") == "1" and "edge-ffn-residual-nc" in modes:
            from orb_models.forcefield.kernels.ffn_rms_residual.route import edge_operation as rms_edge_operation

            rms_lib = Path(__file__).parent / "captures" / "nc-ffn-rms-residual-sm120.so"
            edge_override = rms_edge_operation(rms_lib, fuse_forward=True)
        elif "edge-ffn-residual-nc" in modes:
            from orb_models.forcefield.kernels.edge_ffn_residual.ops import edge_operation

            edge_override = edge_operation()
        elif unpadded_c and not is_direct_arch:
            from orb_models.forcefield.kernels.unpadded_attention.c_fast_blocks import (
                c_ffn_edge_residual_override,
                c_ffn_node_residual_override,
                c_pointwise_ffn_pair_tier1_override,
            )

            edge_override = c_ffn_edge_residual_override
            node_override = c_ffn_node_residual_override
            pair_override = c_pointwise_ffn_pair_tier1_override
        if unpadded_nc and is_direct_arch:
            from orb_models.forcefield.kernels.unpadded_attention.unpadded_nc_attention import (
                ensure_nc_unpadded_loaded,
                make_nc_ffn_edge_override,
                nc_ffn_node_tf32_override,
                nc_pointwise_ffn_pair_tf32_override,
            )

            ensure_nc_unpadded_loaded()
            edge_override = make_nc_ffn_edge_override(edge_override)
            node_override = nc_ffn_node_tf32_override
            pair_override = nc_pointwise_ffn_pair_tf32_override
        parallel_pointwise(
            streams=compute_lanes,
            edge_override=edge_override,
            node_override=node_override,
            pair_override=pair_override,
            single_stream=unpadded_attention,
        )
    if experiment == "layout-norm-metric-parallel-heads":
        from parallel_conservative_heads import install as parallel_heads

        parallel_heads()
    if "parallel-buckets" in experiment:
        architecture = "direct" if (experiment.startswith("typed-norm-") or experiment in nc_fast_experiments) else "conservative"
        use_final_center = "final-center-nc" in modes or os.environ.get("E113_TRY_C_FINAL_EDGE_CENTER") == "1"
        if unpadded_attention:
            from unpadded_attention_runtime import install as install_unpadded_attention

            install_unpadded_attention(
                trainer_module,
                active_var=unpadded_active,
                architecture=architecture,
                final_center=use_final_center,
            )
        else:
            from parallel_attention_buckets import install as parallel_buckets

            full_bucket = "balanced" if "-buckets-balanced-" in experiment else None
            pack_inputs = None
            if "pack" in modes:
                from orb_models.forcefield.kernels.bucket_pack import configure_bucket_pack

                pack_inputs = configure_bucket_pack(trainer_module, collect=False)
            use_nc_live_output = (
                architecture == "direct"
                and ("live-output-w64-nc" in modes or os.environ.get("E113_NC_TRY_LIVE_OUTPUT_ALL") == "1")
            )
            use_edge_readout = "edge-readout" in modes or os.environ.get("E113_TRY_C_EDGE_READOUT") == "1"
            parallel_buckets(trainer_module, architecture=architecture, full_bucket=full_bucket,
                             lease_outputs=lease_bucket_outputs, streams=compute_lanes,
                             pack_inputs=pack_inputs, edge_readout=use_edge_readout,
                             joint_input_pack="joint-input-pack" in modes,
                             c_input_adjoint="c-input-adjoint" in modes,
                             final_center=use_final_center,
                             nc_live_output=use_nc_live_output)
    if "-update-stream" in experiment:
        from parameter_update_stream import install as parameter_update_stream

        parameter_update_stream(trainer_module, fused_adamw_ema=fused_update)
    if experiment.endswith("-matrix-exp"):
        from matrix_exp_transfer import load_prebuilt

        load_prebuilt(Path(__file__).parent / "build-matrix-exp-transfer-v211-v3" / "e113_matrix_exp_transfer.so")
    if "-bounded-clip" in experiment:
        from bounded_clip_certificate import install as bounded_clip

        is_c = experiment in new_c_experiments
        has_msync = is_c or experiment in nc_fast_experiments
        bounded_clip(trainer_module, conservative=is_c,
                     host_counts=experiment.endswith("-host-counts"),
                     with_metric_sync=has_msync)
    if single_metric:
        from single_metric_collective import install as single_metric_collective

        arch = "direct" if (experiment.startswith("typed-norm-") or experiment in nc_fast_experiments) else "conservative"
        single_metric_collective(trainer_module, architecture=arch)
    if nc_async_checks:
        from nc_async_step_checks import install as install_nc_async_checks

        install_nc_async_checks(trainer_module)
    collection_trace = None
    if gc_trace:
        from gc_trace import install as install_gc_trace

        collection_trace = install_gc_trace()
    if gc_freeze:
        from gc_freeze_initialized import install as freeze_initialized_gc

        options = {} if collection_trace is None else {"collect": collection_trace.collect}
        freeze_initialized_gc(trainer_module, **options)
    if experiment == "layout-norm-metric-softmax":
        from orb_models.forcefield import _pet_transformer
        from c_attention_softmax_exact import install as softmax, load_prebuilt

        load_prebuilt(Path(__file__).parent / "build-c-softmax-v211" / "e113_c_attention_softmax_exact.so")
        softmax(_pet_transformer)
    if exact_reverse_norm or experiment in {"layout-norm-metric-reverse-norm",
                                           "layout-norm-metric-parallel-reverse-norm"}:
        from reverse_norm_exact import install as reverse_norm

        reverse_norm(Path(__file__).parent / "build-reverse-norm-v211" / "e113_reverse_norm_exact.so")
    if wave_prefix:
        from conservative_wave_prefix import install as conservative_wave_prefix

        conservative_wave_prefix(trainer_module)
    if exact_geometry:
        from c_exact_geometry import install as c_exact_geometry

        c_exact_geometry()
    if detached_metrics:
        from c_detached_step_metrics import install as c_detached_step_metrics

        c_detached_step_metrics(trainer_module)
    if release_wave_one:
        from c_release_wave_one import install as c_release_wave_one

        c_release_wave_one(trainer_module)
    if telemetry_dir := os.environ.get("E113_RANK_COMPUTE_TELEMETRY_DIR"):
        from rank_compute_telemetry import install as install_rank_compute_telemetry

        install_rank_compute_telemetry(trainer_module, telemetry_dir)
    if output := os.environ.get("E113_OTHER_AUDIT_DIR"):
        from audit import install as audit

        audit(trainer_module, output)
