"""Experimental CloudRobo-WM 1.2 RoboTwin training with ColossalAI ZeRO-2.

Requires the matching official release on PYTHONPATH and validated inputs. This
entry is not the upstream 288-rank launcher. Check real-model parity before use
for a production or benchmark run.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from examples.worldmodel.cloudrobo_wm.sampling12 import AccumulatingRankBatchSampler, gradient_order_from_template


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "data", "assets", "weights", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--config", type=Path, help="Validated 1.2 RoboTwin config; defaults to the release config")
    p.add_argument("--resume", type=Path)
    p.add_argument("--acceptance", type=Path, help="Official input-validation receipt")
    p.add_argument(
        "--smoke-unvalidated",
        action="store_true",
        help="Run up to 21 experimental updates, or 200 with --no-save, before full input acceptance",
    )
    p.add_argument("--no-save", action="store_true", help="Skip checkpoint writes for a short smoke test")
    p.add_argument(
        "--attention-parity", action="store_true", help="Compare official and ColossalAI attention on the same batch"
    )
    p.add_argument(
        "--reference-attention", action="store_true", help="Use the official attention path with ColossalAI ZeRO"
    )
    p.add_argument(
        "--official-seeding", action="store_true", help="Match the official per-rank initialization RNG sequence"
    )
    p.add_argument(
        "--official-metrics", action="store_true", help="Record official global mean metrics for batch-1 comparison"
    )
    p.add_argument(
        "--audit-first",
        action="store_true",
        help="Hash the rank-zero input, RNG, gradients and selected updated tensors",
    )
    p.add_argument("--audit-all-parameters", action="store_true", help="Audit all ranks and all updated parameters")
    p.add_argument(
        "--audit-reduced-norm", action="store_true", help="Measure FP32 and BF16-rounded reduced gradient norms"
    )
    p.add_argument(
        "--experimental-ds-rounding", action="store_true", help="Experimentally round reduced gradients through BF16"
    )
    p.add_argument("--phase-profile", action="store_true", help="Synchronize and record diagnostic phase timings")
    p.add_argument("--phase-profile-detail", action="store_true", help="Profile synchronized optimizer subphases")
    p.add_argument("--phase-profile-model", action="store_true", help="Profile synchronized model subphases and shapes")
    p.add_argument("--colossal-mot", action="store_true", help="Use the experimental ColossalAI MoT layer driver")
    p.add_argument("--zero-bucket-m", type=int, default=12, help="ZeRO reduction bucket size in Mi elements")
    p.add_argument("--experimental-foreach", action="store_true", help="Test multi-tensor AdamW in a bounded run")
    p.add_argument(
        "--exact-accumulation",
        action="store_true",
        help="Replay up to four microbatches with update-wide per-loss counts",
    )
    p.add_argument(
        "--audit-accumulated-update",
        action="store_true",
        help="Hash all reduced shards and updated parameters for one accumulated update",
    )
    p.add_argument(
        "--audit-final-state", action="store_true", help="Write per-rank final model and optimizer state digests"
    )
    p.add_argument("--bsh-fast-attention", action="store_true", help="Experiment with NPU BSH attention")
    p.add_argument("--npu-fp32-rope", action="store_true", help="Experiment with FP32 NPU rotary operations")
    p.add_argument("--npu-gelu", action="store_true", help="Experiment with NPU tanh GELU")
    p.add_argument("--zero-allgather-bucket-m", type=int, default=None)
    p.add_argument(
        "--zero-reuse-fp32-grad",
        action="store_true",
        help="Reuse on-device FP32 reduced grad shards in-place during optimizer.step()",
    )
    p.add_argument("--zero-flat-param", action="store_true", help="Experiment with flattened ZeRO parameters")
    p.add_argument(
        "--zero-flat-ds-exact", action="store_true", help="Experiment with DeepSpeed-style flat optimizer behavior"
    )
    p.add_argument(
        "--experimental-ds-grad-clip", action="store_true", help="Experiment with DeepSpeed-style gradient clipping"
    )
    p.add_argument("--zero-overlap-comm", action="store_true")
    p.add_argument("--experimental-npu-fused-adamw", action="store_true")
    p.add_argument("--mot-checkpoint-layers", type=int, default=-1)
    p.add_argument(
        "--kernel-parity", action="store_true", help="Paired real-model loss and gradient comparison for one operator"
    )
    p.add_argument("--microbatch", type=int, default=1)
    p.add_argument("--accumulation", type=int, default=432)
    p.add_argument("--schedule-total-updates", type=int)
    p.add_argument("--schedule-warmup-updates", type=int)
    p.add_argument("--steps", type=int, required=True, help="Absolute optimizer update target")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--save-every", type=int, default=1000)
    args = p.parse_args(argv)
    if min(args.microbatch, args.accumulation, args.steps, args.save_every, args.zero_bucket_m) < 1 or args.workers < 0:
        p.error("Batch, accumulation, steps and save interval must be positive; workers must be nonnegative")
    if (args.acceptance is None) == (not args.smoke_unvalidated):
        p.error("Provide exactly one of --acceptance or --smoke-unvalidated")
    flat_accum_experiment = args.zero_flat_ds_exact and args.smoke_unvalidated and args.no_save and not args.resume
    if args.smoke_unvalidated and (
        args.steps > (200 if args.no_save else 21) or args.accumulation > (432 if flat_accum_experiment else 4)
    ):
        p.error("Unvalidated smoke limits exceeded for steps or accumulation")
    if args.schedule_total_updates is not None or args.schedule_warmup_updates is not None:
        if not args.smoke_unvalidated or not args.no_save or args.resume:
            p.error("Schedule overrides require a fresh unvalidated no-save run")
        if args.schedule_total_updates is None or args.schedule_total_updates < 1:
            p.error("Schedule overrides require a positive --schedule-total-updates")
        if args.steps > args.schedule_total_updates:
            p.error("Target exceeds schedule total updates")
        if (
            args.schedule_warmup_updates is not None
            and not 0 <= args.schedule_warmup_updates <= args.schedule_total_updates
        ):
            p.error("Schedule warmup must lie between zero and total updates")
    if not args.smoke_unvalidated and args.accumulation > 1:
        p.error(
            "Full training with accumulation is disabled until the official global valid-count loss normalization is reproduced"
        )
    if args.no_save and not args.smoke_unvalidated:
        p.error("--no-save is only available for an unvalidated smoke test")
    if args.attention_parity and (
        not args.smoke_unvalidated or not args.no_save or args.accumulation != 1 or args.resume
    ):
        p.error("--attention-parity requires a fresh --smoke-unvalidated --no-save run with accumulation 1")
    if args.attention_parity and args.reference_attention:
        p.error("--attention-parity chooses both attention paths and cannot be combined with --reference-attention")
    if args.official_metrics and args.accumulation != 1 and not flat_accum_experiment:
        p.error("--official-metrics with accumulation requires the fresh flat DS-exact experiment")
    if args.audit_first and (
        not args.smoke_unvalidated or not args.no_save or args.steps != 1 or args.accumulation != 1
    ):
        p.error("--audit-first requires a one-step unvalidated no-save run")
    if args.audit_all_parameters and not args.audit_first:
        p.error("--audit-all-parameters requires --audit-first")
    if args.audit_reduced_norm and (
        not args.smoke_unvalidated or not args.no_save or args.steps != 1 or args.accumulation != 1
    ):
        p.error("--audit-reduced-norm requires a one-step unvalidated no-save run")
    if args.experimental_ds_rounding and (
        not args.smoke_unvalidated
        or not args.no_save
        or args.resume
        or (args.accumulation != 1 and not args.exact_accumulation and not flat_accum_experiment)
    ):
        p.error("--experimental-ds-rounding requires a fresh no-save run with an allowed accumulation mode")
    if args.colossal_mot and (
        not args.smoke_unvalidated
        or not args.no_save
        or args.resume
        or (args.accumulation != 1 and not args.exact_accumulation and not flat_accum_experiment)
    ):
        p.error("--colossal-mot requires a fresh no-save run with an allowed accumulation mode")
    if args.zero_bucket_m != 12 and (not args.smoke_unvalidated or not args.no_save or args.resume):
        p.error("--zero-bucket-m changes are limited to fresh, unvalidated, no-save runs")
    if args.phase_profile_detail and (not args.phase_profile or not args.smoke_unvalidated or not args.no_save):
        p.error("--phase-profile-detail requires --phase-profile --smoke-unvalidated --no-save")
    if args.phase_profile_model and (not args.phase_profile or not args.smoke_unvalidated or not args.no_save):
        p.error("--phase-profile-model requires --phase-profile --smoke-unvalidated --no-save")
    if args.experimental_foreach and (not args.smoke_unvalidated or not args.no_save or args.resume):
        p.error("--experimental-foreach requires a fresh, unvalidated, no-save run")
    if args.exact_accumulation and (
        not args.smoke_unvalidated or not args.no_save or args.resume or not 2 <= args.accumulation <= 4
    ):
        p.error("--exact-accumulation requires fresh no-save smoke and accumulation 2 through 4")
    if args.exact_accumulation and (args.audit_first or args.attention_parity or args.audit_reduced_norm):
        p.error("--exact-accumulation cannot be combined with first-step or attention audits")
    if args.audit_accumulated_update and (not args.exact_accumulation or args.steps != 1):
        p.error("--audit-accumulated-update requires --exact-accumulation and one update")
    if args.bsh_fast_attention and args.reference_attention:
        p.error("--bsh-fast-attention cannot be combined with --reference-attention")
    if args.experimental_foreach and args.experimental_npu_fused_adamw:
        p.error("Choose only one experimental AdamW backend")
    if args.zero_allgather_bucket_m is not None and args.zero_allgather_bucket_m < 1:
        p.error("--zero-allgather-bucket-m must be positive")
    if args.zero_flat_ds_exact and (
        not args.zero_flat_param
        or not args.experimental_ds_rounding
        or not args.smoke_unvalidated
        or not args.no_save
        or args.resume
    ):
        p.error(
            "--zero-flat-ds-exact requires --zero-flat-param, --experimental-ds-rounding, and a fresh unvalidated no-save run"
        )
    if args.audit_final_state and (not args.smoke_unvalidated or not args.no_save or args.resume):
        p.error("--audit-final-state requires a fresh unvalidated no-save run")
    if args.zero_flat_param and (
        args.zero_reuse_fp32_grad
        or args.zero_overlap_comm
        or args.zero_allgather_bucket_m is not None
        or args.experimental_foreach
    ):
        p.error(
            "--zero-flat-param cannot be combined with --zero-reuse-fp32-grad, --zero-overlap-comm, --zero-allgather-bucket-m or --experimental-foreach"
        )
    if args.zero_flat_param and (
        args.audit_reduced_norm or args.audit_accumulated_update or args.kernel_parity or args.attention_parity
    ):
        p.error("--zero-flat-param cannot be combined with shard-based gradient or parity audits")
    if args.mot_checkpoint_layers < -1:
        p.error("--mot-checkpoint-layers must be -1 or nonnegative")
    new_experiments = (
        args.bsh_fast_attention
        or args.npu_fp32_rope
        or args.npu_gelu
        or args.zero_allgather_bucket_m is not None
        or args.zero_overlap_comm
        or args.zero_reuse_fp32_grad
        or args.zero_flat_param
        or args.experimental_ds_grad_clip
        or args.experimental_npu_fused_adamw
        or args.mot_checkpoint_layers != -1
    )
    if new_experiments and (not args.smoke_unvalidated or not args.no_save or args.resume):
        p.error("Experiments require a fresh, unvalidated, no-save run")
    if (
        args.bsh_fast_attention or args.npu_fp32_rope or args.npu_gelu or args.mot_checkpoint_layers != -1
    ) and not args.colossal_mot:
        p.error("Operator and checkpoint experiments require --colossal-mot")
    parity_experiments = (
        args.bsh_fast_attention or args.npu_fp32_rope or args.npu_gelu or args.mot_checkpoint_layers != -1
    )
    if args.kernel_parity and (
        args.steps != 1
        or args.accumulation != 1
        or not args.no_save
        or not args.smoke_unvalidated
        or args.resume
        or not args.colossal_mot
        or not parity_experiments
        or args.attention_parity
    ):
        p.error("--kernel-parity requires an experiment, one step, accumulation 1 and a fresh no-save smoke run")
    return args


def main():
    args = parse_args()
    release = args.release.resolve()
    config_path = (args.config or release / "configs/robotwin_posttrain_video_action.json").resolve()
    config = json.loads(config_path.read_text())
    manifest = release / "configs/initialization.json"
    config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    release_sha = hashlib.sha256((release / "FILES_SHA256.json").read_bytes()).hexdigest()
    inputs = config["inputs"]
    for key, expected in (
        ("reader_protocols", release / "configs/original_protocols.json"),
        ("initialization_manifest", manifest),
    ):
        configured = Path(inputs[key])
        if not configured.is_absolute():
            configured = config_path.parent / configured
        if configured.resolve() != expected.resolve():
            raise ValueError(f"Validated {key} does not match the selected release")
    for name, actual in (("data_root", args.data), ("asset_root", args.assets), ("initialization", args.weights)):
        if Path(inputs[name]).resolve() != actual.resolve():
            raise ValueError(f"Validated {name} differs from the requested input path")
    media_receipt = Path(inputs["media_replica_receipt"])
    if not media_receipt.is_absolute():
        media_receipt = config_path.parent / media_receipt
    media_sha = hashlib.sha256(media_receipt.read_bytes()).hexdigest()
    if args.acceptance is not None:
        proof = json.loads(args.acceptance.read_text())
        if (
            not proof.get("passed")
            or proof.get("manifest_sha256") != release_sha
            or config_sha not in proof.get("config_sha256", [])
        ):
            raise ValueError("Official input-validation receipt does not match this release and config")
        result = proof["results"][proof["config_sha256"].index(config_sha)]
        if media_sha != result.get("media_receipt_sha256"):
            raise ValueError("RoboTwin media receipt changed after validation")
    os.environ["CLOUDROBO_WM_MEDIA_REPLICA_RECEIPT"] = str(media_receipt.resolve())
    os.environ["CLOUDROBO_WM_DATA_ROOT"] = str(args.data.resolve())
    os.environ["CLOUDROBO_WM_ROBOTWIN_PROTOCOLS"] = str(release / "configs/original_protocols.json")
    os.environ["CLOUDROBO_WM_REAL_ROPE"] = "1"
    os.environ.setdefault("HCCL_DETERMINISTIC", "true")
    os.environ.setdefault("HCCL_INTER_HCCS_DISABLE", "TRUE")
    import cloudrobo_wm
    from cloudrobo_wm.posttrain.initialization import load_pretraining, verify_initialization
    from cloudrobo_wm.posttrain.model_factory import create_model, trainable_mode
    from cloudrobo_wm.posttrain.options import PosttrainOptions
    from cloudrobo_wm.posttrain.platform.ascend_runtime import initialize_runtime
    from cloudrobo_wm.posttrain.platform.backend import Backend
    from cloudrobo_wm.posttrain.platform.io import atomic_json, digest
    from cloudrobo_wm.posttrain.training import build_dataset, build_scheduler, worker_init
    from cloudrobo_wm.posttrain.training_metrics import reduce_training_metrics

    if Path(cloudrobo_wm.__file__).resolve().parent != (release / "src/cloudrobo_wm").resolve():
        raise ValueError("PYTHONPATH must select the matching official release")
    from colossalai.booster import Booster
    from colossalai.multimodal.checkpoint import apply_checkpoint, save_checkpoint, validate_checkpoint
    from colossalai.zero.low_level import GradientOrderConfig
    from examples.worldmodel.cloudrobo_wm.flat_zero12 import CloudRoboHybridParallelPlugin
    from examples.worldmodel.cloudrobo_wm.policy import CloudRoboAttentionPolicy

    runtime = initialize_runtime(
        dict(
            backend="npu",
            distributed_backend="zero2",
            storage="shared",
            runtime_timeout_seconds=7200,
            runtime_control_timeout_seconds=1800,
        )
    )
    try:
        rank, world = runtime.rank, runtime.world_size
        if world != 8:
            raise ValueError("This experimental entry requires exactly eight ranks")
        backend = Backend("npu", runtime.local_rank)
        backend.cpu_group = runtime.cpu_group
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
        if args.official_seeding:
            backend.seed(42 + rank)
        selection = PosttrainOptions(**config["posttrain"])
        dataset = build_dataset(config["data"], args.data, selection, stage="robotwin")
        schedule, optim = config["schedule"], config["optimizer"]
        if len(dataset) != schedule["population_windows"]:
            raise ValueError("Dataset population differs from the official RoboTwin recipe")
        global_batch = world * args.microbatch * args.accumulation
        sampler = dataset.make_sampler(
            seed=42, batch_size=args.microbatch, num_processes=world, accumulation_steps=args.accumulation
        )
        updates_per_epoch = sampler.samples_per_epoch // global_batch
        total = args.schedule_total_updates or updates_per_epoch * schedule["epochs"]
        warmup = (
            args.schedule_warmup_updates
            if args.schedule_warmup_updates is not None
            else int(total * schedule["warmup_fraction"])
        )
        if args.steps > total:
            raise ValueError("Target exceeds the derived complete schedule")
        # All ranks initialize newly introduced tensors identically. Rank-specific
        # RNG streams begin only after model construction and tensor loading.
        if not args.official_seeding:
            backend.seed(42)
        verification = [None]
        if rank == 0:
            try:
                verification[0] = {"verified": verify_initialization(args.weights, manifest)}
            except Exception as error:
                verification[0] = {"error": f"{type(error).__name__}: {error}"}
        dist.broadcast_object_list(verification, src=0, group=runtime.cpu_group)
        if "error" in verification[0]:
            raise ValueError(verification[0]["error"])
        verified = verification[0]["verified"]
        model = create_model(config["model_architecture"], args.assets, device=backend.device, options=selection)
        model.bind_multisource_contract(dataset.checkpoint_contract)
        initialization = load_pretraining(model, args.weights, manifest, verified=verified)
        model = trainable_mode(model)
        params = {name: value for name, value in model.named_parameters() if value.requires_grad}
        template = json.loads((release / "configs/robotwin_gradient_order.json").read_text())
        order = gradient_order_from_template(params, template)
        touched = set()

        def mark_touched(name):
            def hook(gradient):
                touched.add(name)
                return gradient

            return hook

        [parameter.register_hook(mark_touched(name)) for name, parameter in params.items()]
        if args.official_seeding:
            # DeepSpeed broadcasts the rank-zero training model at engine setup.
            # Preserve rank-local RNG states, including model construction draws.
            for parameter in params.values():
                dist.broadcast(parameter.data, src=0)
        else:
            backend.seed(42 + rank)
        contract = dict(
            version="cloudrobo_wm.colossalai.1.2.experimental.v1",
            source_manifest_sha256=hashlib.sha256((release / "FILES_SHA256.json").read_bytes()).hexdigest(),
            config=config,
            sampler=sampler.contract,
            data=dataset.checkpoint_contract,
            initialization_sha256=initialization["source_sha256"],
            world=world,
            microbatch=args.microbatch,
            accumulation=args.accumulation,
            smoke_unvalidated=args.smoke_unvalidated,
            media_receipt_sha256=media_sha,
            attention="official" if args.reference_attention else "colossal",
            seed_protocol="official" if args.official_seeding else "shared_init_reset",
            global_batch=global_batch,
            total=total,
            warmup=warmup,
        )
        if len(set(runtime.gather_objects(digest(contract)))) != 1:
            raise ValueError("Training contracts differ across ranks")
        first_audit = None
        if args.audit_first and (rank == 0 or args.audit_all_parameters):
            from examples.worldmodel.cloudrobo_wm.audit12 import FirstStepAudit

            first_audit = FirstStepAudit(model, args.output, all_parameters=args.audit_all_parameters, rank=rank)
        output_error = None
        if rank == 0:
            try:
                args.output.mkdir(parents=True, exist_ok=True)
                target = args.output / "RUN_CONTRACT.json"
                if target.exists() and (
                    args.resume is None or digest(json.loads(target.read_text())) != digest(contract)
                ):
                    raise ValueError("Output belongs to an existing or different run")
                atomic_json(target, contract)
            except Exception as error:
                output_error = error
        runtime.agree_or_raise(output_error, stage="output setup")
        optimizer_options = dict(
            lr=schedule["learning_rate"], betas=tuple(optim["betas"]), weight_decay=optim["weight_decay"]
        )
        if args.experimental_npu_fused_adamw:
            import torch_npu

            optimizer = torch_npu.optim.NpuFusedAdamW(params.values(), **optimizer_options)
        else:
            optimizer = torch.optim.AdamW(
                params.values(), **optimizer_options, foreach=args.experimental_foreach, fused=False
            )
        scheduler = build_scheduler(
            optimizer, total, warmup, schedule["learning_rate"], schedule["minimum_learning_rate"]
        )
        official_attention = model.mot._mixed_attention.__func__
        policy = CloudRoboAttentionPolicy("auto", fast_bsh=args.bsh_fast_attention)
        plugin = CloudRoboHybridParallelPlugin(
            tp_size=1,
            pp_size=1,
            sp_size=1,
            zero_stage=2,
            zero_bucket_size_in_m=args.zero_bucket_m,
            zero_allgather_bucket_size_in_m=args.zero_allgather_bucket_m,
            zero_reuse_fp32_grad=args.zero_reuse_fp32_grad,
            zero_flat_param=args.zero_flat_param,
            zero_flat_ds_exact=args.zero_flat_ds_exact,
            zero_ds_grad_clip=args.experimental_ds_grad_clip,
            precision="bf16",
            cast_inputs=False,
            cast_buffers=False,
            max_norm=optim["gradient_clip"],
            overlap_communication=args.zero_overlap_comm,
            communication_dtype=torch.float32,
            custom_policy=policy,
            zero_gradient_order=GradientOrderConfig(
                mode="explicit",
                parameters=tuple(order),
                missing_grad_policy="zero",
                fp32_reduce=True,
                round_reduced_to_grad_dtype=args.experimental_ds_rounding,
                raise_on_nonfinite=True,
            ),
        )
        booster = Booster(plugin=plugin)
        model, optimizer, _, _, scheduler = booster.boost(model, optimizer, lr_scheduler=scheduler)
        if args.reference_attention:
            import types

            model.unwrap().mot._mixed_attention = types.MethodType(official_attention, model.unwrap().mot)
        profile = None
        if args.phase_profile:
            from examples.worldmodel.cloudrobo_wm.phase_profile12 import PhaseProfile

            profile = PhaseProfile(args.output)
        if args.colossal_mot:
            from examples.worldmodel.cloudrobo_wm.colossal_mot12 import install_colossal_mot

            mot = model.unwrap().mot
            if args.mot_checkpoint_layers >= 0:
                if args.mot_checkpoint_layers > mot.num_layers:
                    raise ValueError("--mot-checkpoint-layers exceeds the MoT layer count")
                mot._colossal_mot_ckpt_mask = tuple(i < args.mot_checkpoint_layers for i in range(mot.num_layers))
            if args.phase_profile_model:
                install_colossal_mot(
                    model.unwrap().mot,
                    profile=profile,
                    shape_log=args.output / "model-shapes-rank00.json" if rank == 0 else None,
                )
            else:
                install_colossal_mot(model.unwrap().mot)
        rope_counts = {"calls": 0}
        flash_counts = {"calls": 0}
        gelu_counts = {"patched_modules": 0, "calls": 0}
        if args.npu_fp32_rope:
            from examples.worldmodel.cloudrobo_wm.kernels12 import install_npu_fp32_rope

            rope_counts = install_npu_fp32_rope(model.unwrap(), backend.device)
        if args.bsh_fast_attention:
            from examples.worldmodel.cloudrobo_wm.kernels12 import install_bsh_flash_attention

            flash_counts = install_bsh_flash_attention(model.unwrap(), policy)
        if args.npu_gelu:
            from examples.worldmodel.cloudrobo_wm.kernels12 import install_npu_gelu

            gelu_counts = install_npu_gelu(model.unwrap())

        def clear_kernel_caches():
            policy.clear_plan_cache()
            rope = getattr(model.unwrap(), "_kernel12_rope", None)
            if rope and "clear_cache" in rope:
                rope["clear_cache"]()

        step = 0
        if args.resume:
            root, state = validate_checkpoint(args.resume, expected_config=contract)

            def restore(extra):
                scheduler.load_state_dict(extra["scheduler"])
                sampler.load_state_dict(extra["sampler"])
                sampler.set_epoch_offset(0)

            apply_checkpoint(root, state, model, optimizer, booster=booster, on_rank_state=restore)
            step = state["step"]
            if step >= args.steps:
                raise ValueError("Resume target must exceed the saved step")
        loader = DataLoader(
            dataset,
            batch_sampler=AccumulatingRankBatchSampler(sampler, rank, world, args.microbatch, args.accumulation),
            num_workers=args.workers,
            worker_init_fn=worker_init,
            pin_memory=True,
            generator=torch.Generator().manual_seed(42),
            **(
                dict(
                    multiprocessing_context="spawn",
                    persistent_workers=True,
                    prefetch_factor=config["runtime"]["prefetch_factor"],
                )
                if args.workers
                else {}
            ),
        )
        if args.attention_parity or args.kernel_parity:
            from examples.worldmodel.cloudrobo_wm.parity12 import run_attention_parity

            sampler.set_epoch(0)
            run_attention_parity(
                model=model,
                optimizer=optimizer,
                booster=booster,
                backend=backend,
                policy=policy,
                sample=next(iter(loader)),
                official_attention=official_attention,
                params=params,
                output=args.output,
                rank=rank,
                world=world,
                seed=42 + rank,
                compare_mot=args.colossal_mot and not args.kernel_parity,
                compare_kernel=(
                    [
                        name
                        for name, enabled in (
                            ("attention", args.bsh_fast_attention),
                            ("rope", args.npu_fp32_rope),
                            ("gelu", args.npu_gelu),
                            ("checkpoint", args.mot_checkpoint_layers != -1),
                        )
                        if enabled
                    ]
                    if args.kernel_parity
                    else None
                ),
                kernel_counts=dict(rope=rope_counts, flash=flash_counts, gelu=gelu_counts),
            )
            return
        from contextlib import nullcontext

        if profile and (args.phase_profile_detail or args.phase_profile_model):
            from colossalai.zero.low_level.bookkeeping.tensor_bucket import TensorBucket

            def instrument(obj, name, label):
                old = getattr(obj, name, None)
                if not callable(old):
                    return

                def measured(*pos, **kw):
                    with profile.section(label):
                        return old(*pos, **kw)

                setattr(obj, name, measured)

            for method in (
                "_compute_grad_norm",
                "_multi_tensor_copy",
                "_unscale_and_clip_grads",
                "_flat_all_gather",
                "_flush_flat_bucket",
                "_flush_flat_ds_bucket",
                "_flat_ds_step",
            ):
                instrument(optimizer, method, method)
            instrument(optimizer.optim, "step", "adamw_step")
            instrument(TensorBucket, "all_gather", "bucket_all_gather")
            if args.phase_profile_model:
                raw = model.unwrap()
                for method in ("_encode_history", "build_inputs", "_encode_video_latents", "_perception_loss"):
                    instrument(raw, method, method)
                for owner, method, label in (
                    (getattr(raw, "dino_encoder", None), "encode_video", "dino_encode_video"),
                    (getattr(raw, "pointmap_encoder", None), "encode_composite", "pointmap_encode_composite"),
                    (getattr(raw, "mot", None), "forward", "mot_forward"),
                    (optimizer, "_run_single_bucket_reduction", "zero_bucket_reduce"),
                ):
                    if owner is not None:
                        instrument(owner, method, label)
        section = profile.section if profile else lambda name: nullcontext()
        normalizer = None
        if args.exact_accumulation:
            import cloudrobo_wm.posttrain.models.multisource_cloudrobo_wm as loss_module

            from examples.worldmodel.cloudrobo_wm.accumulation12 import (
                GlobalCountReplay,
                restore_rng,
                same_rng,
                snapshot_rng,
            )

            normalizer = GlobalCountReplay(loss_module, args.accumulation)
            normalizer.__enter__()

        def batches_with_probe(source):
            from itertools import islice

            iterator = iter(source)
            while True:
                samples = list(islice(iterator, args.accumulation))
                if not samples:
                    return
                if len(samples) != args.accumulation:
                    raise RuntimeError("Incomplete accumulation batch")
                before = snapshot_rng()
                expected_rng = []
                normalizer.start_probe()
                for sample in samples:
                    normalizer.next_probe()
                    model.unwrap()._perception_step = step
                    with torch.no_grad(), backend.autocast():
                        model(sample)
                    expected_rng.append(snapshot_rng())
                    clear_kernel_caches()
                normalizer.finish_probe()
                restore_rng(before)
                for index, sample in enumerate(samples):
                    normalizer.next_replay(index)
                    yield sample, expected_rng[index]

        metrics = (args.output / "metrics.jsonl").open("a", buffering=1) if rank == 0 else None
        try:
            while step < args.steps:
                sampler.set_epoch(step // updates_per_epoch)
                seen, losses, count, started = [], [], 0, time.monotonic()
                metric_loss_sum, metric_value_sums, compute_sum = None, None, 0.0
                iterable = batches_with_probe(loader) if normalizer else ((sample, None) for sample in loader)
                for sample, expected_rng in iterable:
                    compute_started = time.monotonic()
                    if count == 0 and args.zero_flat_ds_exact:
                        started = compute_started
                    indices = torch.stack((sample["window_index"], sample["sample_position"]), dim=1).to(backend.device)
                    gathered = [torch.empty_like(indices) for _ in range(world)]
                    dist.all_gather(gathered, indices)
                    seen.extend(tuple(x) for item in gathered for x in item.cpu().tolist())
                    model.unwrap()._perception_step = step
                    if first_audit is not None and not first_audit.seen_input:
                        first_audit.record_input(sample)
                    with section("forward"):
                        with backend.autocast():
                            loss, values = model(sample)
                    if normalizer:
                        normalizer.finish_replay()
                        rng_ok = torch.tensor(
                            int(same_rng(snapshot_rng(), expected_rng)), dtype=torch.int32, device=backend.device
                        )
                        dist.all_reduce(rng_ok, op=dist.ReduceOp.MIN)
                        if not rng_ok.item():
                            raise RuntimeError("Probe and training forward RNG diverged; refusing optimizer update")
                    finite = torch.isfinite(loss.detach()).to(torch.int32)
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                    if not finite.item():
                        raise FloatingPointError("Nonfinite CloudRobo loss")
                    with section("backward"):
                        booster.backward(loss / args.accumulation, optimizer)
                    losses.append(float(loss.detach()))
                    if args.official_metrics and args.zero_flat_ds_exact:
                        metric_loss = loss.detach().to(dtype=torch.float32)
                        metric_values = {
                            name: torch.as_tensor(value, dtype=torch.float32, device=backend.device).detach()
                            for name, value in values.items()
                        }
                        if metric_loss_sum is None:
                            metric_loss_sum = metric_loss.clone()
                            metric_value_sums = {name: value.clone() for name, value in metric_values.items()}
                        else:
                            if metric_value_sums.keys() != metric_values.keys():
                                raise ValueError("Microbatch metric schemas differ")
                            metric_loss_sum.add_(metric_loss)
                            for name, value in metric_values.items():
                                metric_value_sums[name].add_(value)
                    if args.zero_flat_ds_exact:
                        del loss, values
                    count += 1
                    clear_kernel_caches()
                    if count != args.accumulation:
                        compute_sum += time.monotonic() - compute_started
                        continue
                    # Ordered reductions insert zero shards for locally absent
                    # branches, but the upstream recipe rejects an optimizer
                    # update if any shared trainable parameter was untouched.
                    missing = [name for name in order if name not in touched]
                    complete = torch.tensor(int(not missing), device=backend.device)
                    dist.all_reduce(complete, op=dist.ReduceOp.MIN)
                    if not complete.item():
                        raise RuntimeError(f"An active parameter was untouched during this update: {missing[:8]}")
                    if args.audit_reduced_norm:
                        norms = torch.zeros(2, dtype=torch.float32, device=backend.device)
                        for parameter in params.values():
                            shards = optimizer.get_partitioned_gradients_by_param_id(0, id(parameter))
                            if len(shards) != 1 or shards[0].dtype != torch.float32:
                                raise ValueError("Expected one FP32 ZeRO-2 shard per parameter")
                            value = shards[0]
                            rounded = value.to(torch.bfloat16).float()
                            norms[0] += torch.linalg.vector_norm(value).square()
                            norms[1] += torch.linalg.vector_norm(rounded).square()
                        dist.all_reduce(norms)
                        if rank == 0:
                            (args.output / "reduced-gradient-norms.json").write_text(
                                json.dumps(dict(fp32=float(norms[0].sqrt()), bf16_rounded=float(norms[1].sqrt())))
                                + "\n"
                            )
                    if args.audit_accumulated_update:
                        from examples.worldmodel.cloudrobo_wm.audit12 import _tensor_digest

                        gradient_audit = {
                            name: _tensor_digest(optimizer.get_partitioned_gradients_by_param_id(0, id(p))[0])
                            for name, p in params.items()
                        }
                    final_gradient_digests = None
                    if args.audit_final_state and args.steps == 1:
                        from examples.worldmodel.cloudrobo_wm.audit12 import digest_tensor_mapping

                        if args.zero_flat_ds_exact:
                            gradients = {"0": optimizer._flat_grad}
                        else:
                            gradients = {
                                name: shards
                                for name, p in params.items()
                                if (shards := optimizer.get_partitioned_gradients_by_param_id(0, id(p)))
                            }
                        final_gradient_digests = digest_tensor_mapping(gradients)
                    with section("optimizer"):
                        optimizer.step()
                    if args.audit_accumulated_update:
                        weight_audit = {name: _tensor_digest(p) for name, p in params.items()}
                        (args.output / f"accumulated-audit-rank{rank}.json").write_text(
                            json.dumps(
                                dict(
                                    gradients=gradient_audit,
                                    updated_weights=weight_audit,
                                    counts=[[v.tolist() for v in record] for record in normalizer.records],
                                )
                            )
                            + "\n"
                        )
                    if profile:
                        profile.finish()
                    norm = optimizer.get_grad_norm()
                    if first_audit is not None:
                        first_audit.finish()
                        first_audit = None
                    optimizer.zero_grad()
                    scheduler.step()
                    sampler.commit(global_batch, observed=seen)
                    step += 1
                    backend.synchronize()
                    elapsed = time.monotonic() - started
                    compute_sum += time.monotonic() - compute_started
                    compute_seconds = compute_sum if args.zero_flat_ds_exact or args.accumulation == 1 else None
                    sample_metrics = torch.tensor(
                        [sum(losses) / len(losses), elapsed, compute_sum], device=backend.device
                    )
                    dist.all_reduce(sample_metrics, op=dist.ReduceOp.MAX)
                    exact_loss = None
                    if normalizer:
                        exact_loss = torch.tensor(sum(losses) / len(losses), device=backend.device)
                        dist.all_reduce(exact_loss)
                        exact_loss = float(exact_loss / world)
                    global_metrics = None
                    if args.official_metrics:
                        if args.zero_flat_ds_exact:
                            metric_loss = metric_loss_sum / count
                            metric_values = {name: value / count for name, value in metric_value_sums.items()}
                        else:
                            metric_loss, metric_values = loss, values
                        global_loss, global_values, global_norm = reduce_training_metrics(
                            metric_loss, metric_values, norm
                        )
                        global_metrics = dict(loss=global_loss, values=global_values, grad_norm=global_norm)
                    peak_memory = torch.tensor(
                        [backend.api.max_memory_allocated(), backend.api.max_memory_reserved()],
                        dtype=torch.int64,
                        device=backend.device,
                    )
                    dist.all_reduce(peak_memory, op=dist.ReduceOp.MAX)
                    if rank == 0:
                        row = dict(
                            step=step,
                            microbatches=count,
                            seconds_max=float(sample_metrics[1]),
                            loss_rank_max=float(sample_metrics[0]),
                            grad_norm=float(norm),
                            learning_rate=optimizer.param_groups[0]["lr"],
                            consumed_windows=sampler.committed["position"],
                            peak_allocated_bytes_max=int(peak_memory[0]),
                            peak_reserved_bytes_max=int(peak_memory[1]),
                        )
                        row["kernel_calls_cumulative"] = dict(
                            attention=dict(policy.execution_counts),
                            rope=dict(rope_counts),
                            flash=dict(flash_counts),
                            gelu=dict(gelu_counts),
                        )
                        if normalizer:
                            row["update_loss_global"] = exact_loss
                            row["valid_counts_by_reducer"] = [counts.tolist() for counts in normalizer.totals]
                        if compute_seconds is not None:
                            row.update(
                                wall_seconds_max=float(sample_metrics[1]),
                                wall_seconds_rank0=elapsed,
                                compute_seconds_max=float(sample_metrics[2]),
                                compute_seconds_rank0=compute_seconds,
                            )
                        if global_metrics is not None:
                            row["official_metrics"] = global_metrics
                        metrics.write(json.dumps(row, allow_nan=False) + "\n")
                        if args.zero_flat_ds_exact:
                            display_loss = (
                                global_metrics["loss"] if global_metrics is not None else row["loss_rank_max"]
                            )
                            print(
                                f"[CAI] step={step} loss={display_loss:.9g} gradnorm={float(norm):.9g} "
                                f"lr={row['learning_rate']:.9g} compute_s={float(sample_metrics[2]):.3f} wall_s={float(sample_metrics[1]):.3f}",
                                flush=True,
                            )
                    if not args.no_save and (step == args.steps or step % args.save_every == 0):
                        save_checkpoint(
                            args.output / "checkpoints",
                            model,
                            optimizer,
                            dict(
                                step=step,
                                epoch=step // updates_per_epoch,
                                sampler_cursor=sampler.committed["position"],
                                config=contract,
                            ),
                            booster=booster,
                            on_rank_state=lambda: dict(scheduler=scheduler.state_dict(), sampler=sampler.state_dict()),
                        )
                    touched.clear()
                    seen, losses, count, started = [], [], 0, time.monotonic()
                    metric_loss_sum, metric_value_sums, compute_sum = None, None, 0.0
                    if step >= args.steps:
                        break
                if count:
                    raise RuntimeError("Epoch ended in the middle of an optimizer update")
            if args.audit_final_state:
                from examples.worldmodel.cloudrobo_wm.audit12 import write_final_state

                if args.zero_flat_param:
                    flat_masters = optimizer.optim.param_groups[0]["params"]
                    if len(flat_masters) != 1:
                        raise RuntimeError("Final-state audit requires one flat master per rank")
                    masters = {"0": flat_masters[0]}
                else:
                    master_map = optimizer.get_working_to_master_map()
                    masters = {name: master_map[id(p)] for name, p in params.items()}
                write_final_state(
                    model.unwrap(),
                    masters,
                    optimizer.optim,
                    args.output,
                    rank=rank,
                    step=step,
                    reduced_gradients=final_gradient_digests,
                )
        finally:
            if metrics is not None:
                metrics.close()
            if normalizer is not None:
                normalizer.__exit__(None, None, None)
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
