"""Run the 1.2 official DeepSpeed trainer on 8 ranks for a bounded comparison.

Only topology admission and the final checkpoint write are adapted. The model,
loss, sampler, scheduler and optimizer come from the official release. An
explicit accumulation or schedule override selects a bounded experimental loop.
This is a reduced-topology experiment, not the published 288-rank run.
"""

import argparse
import json
import os
from pathlib import Path


def _run_accumulated(args, release, config, cfg, expected):
    """Run bounded external accumulation with the official ZeRO-2 adapter."""
    import gc
    import socket
    import time
    import uuid

    import cloudrobo_wm.posttrain.training as official
    import torch
    import torch.distributed as dist
    from torch.utils.data import DataLoader

    from examples.worldmodel.cloudrobo_wm.sampling12 import AccumulatingRankBatchSampler

    # Validate the unmodified baseline recipe first; its schedule describes K=1.
    cfg = official.validate_config(cfg)
    topology, schedule, optim, run_config = (cfg[k] for k in ("topology", "schedule", "optimizer", "runtime"))
    if topology != expected:
        raise ValueError("Only the documented eight-rank baseline is admitted")
    selection = official.PosttrainOptions(**cfg["posttrain"])
    stage = cfg.get("stage", "robotwin")
    rank, world, k = int(os.environ["RANK"]), topology["world_size"], args.accumulation
    output = Path(args.output)
    manifest = release / "configs/initialization.json"
    nonce = str(uuid.uuid4())
    os.umask(0)
    os.environ["CLOUDROBO_WM_DATA_ROOT"] = str(Path(args.data).resolve())
    os.environ["DS_ACCELERATOR"] = "npu"
    os.environ["CLOUDROBO_WM_REAL_ROPE"] = "1"
    os.environ["HCCL_DETERMINISTIC"] = "true"
    os.environ.setdefault("HCCL_INTER_HCCS_DISABLE", "TRUE")
    runtime = official.initialize_runtime(
        dict(
            backend="npu",
            distributed_backend="zero2",
            storage="shared",
            output_root=str(output),
            runtime_timeout_seconds=7200,
            runtime_control_timeout_seconds=1800,
            as2=cfg,
        )
    )
    metrics = None
    try:
        if runtime.world_size != world or runtime.local_world_size != topology["local_world_size"]:
            raise ValueError("Initialized ranks differ from the configured topology")
        backend = official.Backend("npu", int(os.environ["LOCAL_RANK"]))
        backend.cpu_group = runtime.cpu_group
        torch.use_deterministic_algorithms(True, warn_only=False)
        backend.seed(42 + rank)
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
        output.mkdir(parents=True, exist_ok=True)
        output.chmod(0o777)
        logs = output / "ranks"
        logs.mkdir(exist_ok=True)
        logs.chmod(0o777)
        official.atomic_json(
            logs / f"rank{rank:06d}.STARTED.json",
            dict(
                rank=rank,
                world=dist.get_world_size(),
                host=socket.gethostname(),
                nonce=nonce,
                deterministic=torch.are_deterministic_algorithms_enabled(),
                communication=optim["communication_dtype"],
            ),
        )
        official.progress(output, "building_dataset")
        dataset = official.build_dataset(cfg["data"], args.data, selection, stage=stage)
        expected_episodes = (433, 457, 433, 388) if stage == "libero" else (2500,)
        if (
            len(dataset) != schedule["population_windows"]
            or tuple(len(m["episodes"]) for m in dataset.manifests) != expected_episodes
        ):
            raise ValueError("Selected posttraining population differs")
        sampler = dataset.make_sampler(seed=42, batch_size=1, num_processes=world, accumulation_steps=k)
        global_batch = world * k
        if sampler.samples_per_epoch % global_batch:
            raise ValueError("Epoch padding must contain complete optimizer updates")
        updates_per_epoch = sampler.samples_per_epoch // global_batch
        derived_total = updates_per_epoch * schedule["epochs"]
        total = args.schedule_total_updates if args.schedule_total_updates is not None else derived_total
        warmup = (
            args.schedule_warmup_updates
            if args.schedule_warmup_updates is not None
            else int(total * schedule["warmup_fraction"])
        )
        if not 1 <= args.steps <= total:
            raise ValueError("Stop step must fall inside the training schedule")
        official.progress(output, "verifying_initialization_file")
        verification = [None]
        if rank == 0:
            try:
                verification[0] = {"verified": official.verify_initialization(args.weights, manifest)}
            except Exception as exc:
                verification[0] = {"error": f"{type(exc).__name__}: {exc}"}
        dist.broadcast_object_list(verification, src=0, group=runtime.cpu_group)
        if "error" in verification[0]:
            raise ValueError(verification[0]["error"])
        official.progress(output, "building_model")
        model = official.create_model(cfg["model_architecture"], args.assets, device=backend.device, options=selection)
        official.progress(output, "loading_initialization_tensors")
        model.bind_multisource_contract(dataset.checkpoint_contract)
        initialization = official.load_pretraining(model, args.weights, manifest, verified=verification[0]["verified"])
        model = official.trainable_mode(model)
        official.progress(output, "initialization_tensors_loaded")
        options = dict(
            learning_rate=schedule["learning_rate"],
            betas=tuple(optim["betas"]),
            weight_decay=optim["weight_decay"],
            max_grad_norm=optim["gradient_clip"],
            communication_dtype=optim["communication_dtype"],
            output_root=str(output),
            trace_gradient_order=False,
        )
        if stage == "robotwin":
            options["gradient_order_path"] = str(release / "configs/robotwin_gradient_order.json")
        optimizer = official.make_optimizer(model, options, backend)
        adapter = official.create_engine(official.TrainingStep(model), optimizer, options, backend, 1, k, world)
        scheduler = official.build_scheduler(
            optimizer, total, warmup, schedule["learning_rate"], schedule["minimum_learning_rate"]
        )
        official.atomic_json(
            logs / f"rank{rank:06d}.STARTUP.json",
            dict(
                rank=rank,
                world=world,
                process_nonce=nonce,
                platform=runtime.kind,
                communication_backend=runtime.environment["communication"],
                framework=runtime.environment["framework"],
                optimizer=adapter.contract,
                seed=42 + rank,
                deterministic=torch.are_deterministic_algorithms_enabled(),
                data_loader=dict(
                    workers=run_config["num_workers_per_rank"],
                    prefetch_factor=run_config["prefetch_factor"],
                    start_method="spawn",
                ),
            ),
        )
        data_contract = dataset.checkpoint_contract.copy()
        for name in ("training_instruction_overlay", "training_prompt_augmentation"):
            if name in data_contract:
                data_contract[name] = {
                    key: value for key, value in data_contract[name].items() if key not in ("root", "text_cache")
                }
        contract = dict(
            protocol="cloudrobo_wm.as2_training.v1",
            configuration={key: value for key, value in cfg.items() if key != "inputs"},
            model_config=cfg["model_architecture"],
            data=data_contract,
            optimizer=adapter.contract,
            initialization_manifest=json.loads(manifest.read_text()),
            code_manifest=official.sha256(release / "FILES_SHA256.json"),
            metrics=official.METRICS_CONTRACT,
            experimental_accumulation=k,
            experimental_schedule=dict(total_updates=total, warmup_updates=warmup, updates_per_epoch=updates_per_epoch),
        )
        if official.digest(contract["initialization_manifest"]) != initialization["source_manifest_sha256"]:
            raise ValueError("Initialization manifest changed after loading")
        contract["initialization_sha256"] = initialization["source_sha256"]
        contract["rgb_geometry_validity"] = (
            "conservative_bilinear_v1" if data_contract["mask_augmented_rgb_tokens"] else "camera_frame_modality_only"
        )
        if stage == "libero":
            contract["model_objectives"] = model._flow_metadata()
            contract["initialization"] = initialization
        if len(set(runtime.gather_objects(official.digest(contract)))) != 1:
            raise ValueError("Cross-rank code/model/data/precision contracts differ")
        if rank == 0:
            official.atomic_json(output / "RUN_CONTRACT.json", contract)
        if run_config.get("gc_freeze", False):
            gc.collect()
            gc.freeze()
            gc.enable()
        official.atomic_json(
            logs / f"rank{rank:06d}.GC.json",
            dict(
                enabled=gc.isenabled(), freeze_count=gc.get_freeze_count(), requested=run_config.get("gc_freeze", False)
            ),
        )
        sampler.set_epoch_offset(0)
        sampler.set_epoch(0)
        loader = DataLoader(
            dataset,
            batch_sampler=AccumulatingRankBatchSampler(sampler, rank, world, 1, k),
            num_workers=run_config["num_workers_per_rank"],
            worker_init_fn=official.worker_init,
            persistent_workers=True,
            prefetch_factor=run_config["prefetch_factor"],
            pin_memory=True,
            generator=torch.Generator().manual_seed(42),
            multiprocessing_context="spawn",
        )
        metrics = (output / "metrics.jsonl").open("a", buffering=1) if rank == 0 else None
        step = 0
        first = True
        while step < args.steps:
            sampler.set_epoch(step // updates_per_epoch)
            count = 0
            observed = []
            loss_sum = None
            value_sums = None
            compute_seconds = 0.0
            for sample in loader:
                started = time.monotonic()
                if count == 0:
                    wall_started = started
                    adapter.begin_update(k)
                if model.perception_config.enabled:
                    model._perception_step = step
                indices = torch.stack((sample["window_index"], sample["sample_position"]), dim=1).to(backend.device)
                actual = [torch.empty_like(indices) for _ in range(world)]
                dist.all_gather(actual, indices)
                observed.extend(tuple(pair) for values in actual for pair in values.cpu().tolist())
                if first:
                    official.atomic_json(
                        logs / f"rank{rank:06d}.NEXT_INPUT.json",
                        dict(
                            step=step + 1,
                            global_cursor=sampler.committed["position"],
                            pairs=indices.cpu().tolist(),
                            process_nonce=nonce,
                        ),
                    )
                    first = False
                with backend.autocast():
                    loss, values = adapter(sample)
                finite = torch.isfinite(loss.detach()).int()
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not finite.item():
                    raise FloatingPointError("Nonfinite training loss; no optimizer/cursor advance")
                local_loss = torch.as_tensor(loss, device=backend.device, dtype=torch.float32).detach()
                local_values = {
                    name: torch.as_tensor(value, device=backend.device, dtype=torch.float32).detach()
                    for name, value in values.items()
                }
                if loss_sum is None:
                    loss_sum, value_sums = local_loss.clone(), {
                        name: value.clone() for name, value in local_values.items()
                    }
                else:
                    if set(value_sums) != set(local_values):
                        raise ValueError("Microbatch metric schemas differ")
                    loss_sum += local_loss
                    for name, value in local_values.items():
                        value_sums[name] += value
                count += 1
                adapter.backward(loss / k, is_last=count == k)
                del loss, values, local_loss, local_values
                if count < k:
                    compute_seconds += time.monotonic() - started
                    continue
                reduced_gradients = None
                if args.audit_final_state and args.steps == 1:
                    from examples.worldmodel.cloudrobo_wm.audit12 import digest_tensor_mapping

                    if adapter._partition_gradients is None:
                        raise RuntimeError("Missing reduced gradients before the audited step")
                    reduced_gradients = digest_tensor_mapping(
                        {str(i): values for i, values in adapter._partition_gradients.items()}
                    )
                norm = adapter.step()
                scheduler.step()
                sampler.commit(global_batch, observed=observed)
                step += 1
                backend.synchronize()
                compute_seconds += time.monotonic() - started
                wall_seconds = time.monotonic() - wall_started
                loss_mean = loss_sum / k
                value_means = {name: value / k for name, value in value_sums.items()}
                global_loss, global_values, global_norm = official.reduce_training_metrics(loss_mean, value_means, norm)
                metadata = dict(
                    step=step,
                    epoch=step / updates_per_epoch,
                    rank=rank,
                    world=world,
                    process_nonce=nonce,
                    seconds=compute_seconds,
                    learning_rate=optimizer.param_groups[0]["lr"],
                    consumed_windows=sampler.committed["position"],
                    skipped_updates=0,
                    replacements=0,
                )
                scalar, global_scalar = official.metric_records(
                    loss_mean, value_means, norm, global_loss, global_values, global_norm, metadata
                )
                if args.record_memory:
                    peaks = torch.tensor(
                        [torch.npu.max_memory_allocated(), torch.npu.max_memory_reserved()],
                        dtype=torch.int64,
                        device=backend.device,
                    )
                    dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
                    global_scalar.update(peak_allocated_bytes_max=int(peaks[0]), peak_reserved_bytes_max=int(peaks[1]))
                timings = torch.tensor([compute_seconds, wall_seconds], dtype=torch.float32, device=backend.device)
                dist.all_reduce(timings, op=dist.ReduceOp.MAX)
                global_scalar.update(
                    microbatches=k,
                    compute_seconds=float(timings[0]),
                    wall_seconds=float(timings[1]),
                    compute_seconds_max=float(timings[0]),
                    wall_seconds_max=float(timings[1]),
                    compute_seconds_rank0=compute_seconds if rank == 0 else None,
                    wall_seconds_rank0=wall_seconds if rank == 0 else None,
                )
                official.atomic_json(logs / f"rank{rank:06d}.STATUS.json", scalar)
                if metrics:
                    official.atomic_json(output / "GLOBAL_STATUS.json", global_scalar)
                    metrics.write(json.dumps(global_scalar, allow_nan=False) + "\n")
                    print(
                        f"[DS] step={step} loss={global_loss:.6g} gradnorm={global_norm:.6g} lr={optimizer.param_groups[0]['lr']:.6g} compute_s={float(timings[0]):.3f} wall_s={float(timings[1]):.3f}",
                        flush=True,
                    )
                if args.audit_final_state and step == args.steps:
                    from examples.worldmodel.cloudrobo_wm.audit12 import write_final_state

                    masters = {
                        str(i): master
                        for i, master in enumerate(adapter.engine.optimizer.single_partition_of_fp32_groups)
                    }
                    write_final_state(
                        adapter.model,
                        masters,
                        adapter.optimizer,
                        output,
                        rank=rank,
                        step=step,
                        reduced_gradients=reduced_gradients,
                    )
                count, observed, loss_sum, value_sums, compute_seconds = 0, [], None, None, 0.0
                if step >= args.steps:
                    break
            if count:
                raise ValueError("Epoch ended inside an optimizer update")
        dist.barrier()
        if rank == 0:
            official.atomic_json(
                output / "FINISHED.json",
                dict(
                    complete=True,
                    step=step,
                    target=args.steps,
                    full_training=step == derived_total,
                    world=world,
                    epochs=schedule["epochs"],
                    consumed_windows=sampler.committed["position"],
                ),
            )
    finally:
        try:
            if metrics:
                metrics.close()
        finally:
            runtime.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("release", "config", "data", "assets", "weights", "output"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--accumulation", type=int, default=1)
    p.add_argument("--schedule-total-updates", type=int)
    p.add_argument("--schedule-warmup-updates", type=int)
    p.add_argument("--audit-first", action="store_true")
    p.add_argument("--audit-final-state", action="store_true")
    p.add_argument("--audit-all-parameters", action="store_true")
    p.add_argument("--phase-profile", action="store_true")
    p.add_argument("--record-memory", action="store_true")
    args = p.parse_args()
    if not 1 <= args.accumulation <= 432:
        p.error("--accumulation must be between 1 and 432")
    if args.schedule_total_updates is not None and (
        args.schedule_total_updates < 1 or args.steps > args.schedule_total_updates
    ):
        p.error("--schedule-total-updates must be positive and at least --steps")
    if args.schedule_warmup_updates is not None and (
        args.schedule_total_updates is None or not 0 <= args.schedule_warmup_updates <= args.schedule_total_updates
    ):
        p.error("--schedule-warmup-updates requires total and must be between 0 and total")
    experimental = args.accumulation != 1 or args.schedule_total_updates is not None
    if experimental and args.accumulation != 1 and args.audit_first:
        p.error("--audit-first requires accumulation=1; its hooks expect one backward")
    if args.audit_all_parameters and not args.audit_first:
        p.error("--audit-all-parameters requires --audit-first")
    if not 1 <= args.steps <= 200:
        p.error("The reduced-topology baseline is limited to 200 steps")
    release = args.release.resolve()
    config = args.config.resolve()
    cfg = json.loads(config.read_text())
    expected = {
        "nodes": 1,
        "local_world_size": 8,
        "world_size": 8,
        "microbatch": 1,
        "gradient_accumulation_steps": 1,
        "global_batch": 8,
    }
    if cfg["topology"] != expected:
        raise ValueError("This baseline requires exactly 8 ranks and batch 1")
    if cfg["runtime"]["num_workers_per_rank"] < 1:
        raise ValueError("The official DataLoader requires at least one worker per rank")
    os.environ["CLOUDROBO_WM_ROBOTWIN_PROTOCOLS"] = str(release / "configs/original_protocols.json")
    os.environ["CLOUDROBO_WM_MEDIA_REPLICA_RECEIPT"] = str(release / "ROBOTWIN_MEDIA_RECEIPT.local.json")
    os.environ["CLOUDROBO_WM_REAL_ROPE"] = "1"
    import cloudrobo_wm

    if Path(cloudrobo_wm.__file__).resolve().parent != (release / "src/cloudrobo_wm").resolve():
        raise ValueError("PYTHONPATH must select the official release")
    import cloudrobo_wm.posttrain.training as official

    if args.record_memory and not experimental:
        import torch
        import torch.distributed as dist

        original_metric_records = official.metric_records

        def records_with_memory(*pos, **kw):
            local_row, global_row = original_metric_records(*pos, **kw)
            peaks = torch.tensor(
                [torch.npu.max_memory_allocated(), torch.npu.max_memory_reserved()],
                dtype=torch.int64,
                device=torch.device("npu", torch.npu.current_device()),
            )
            dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
            global_row["peak_allocated_bytes_max"], global_row["peak_reserved_bytes_max"] = peaks.tolist()
            return local_row, global_row

        official.metric_records = records_with_memory
    if args.phase_profile:
        from cloudrobo_wm.posttrain.platform.zero2 import Zero2Adapter

        from examples.worldmodel.cloudrobo_wm.phase_profile12 import PhaseProfile

        profile = PhaseProfile(args.output)
        for method, label in (("__call__", "forward"), ("backward", "backward"), ("step", "optimizer")):
            original = getattr(Zero2Adapter, method)

            def wrap(fn, phase):
                def measured(self, *pos, **kw):
                    with profile.section(phase):
                        result = fn(self, *pos, **kw)
                    if phase == "optimizer":
                        profile.finish()
                    return result

                return measured

            setattr(Zero2Adapter, method, wrap(original, label))
    if not experimental:
        final_adapter = [None]
        reduced_gradients = [None]
        if args.audit_first or args.audit_final_state:
            from cloudrobo_wm.posttrain.platform.zero2 import Zero2Adapter

            from examples.worldmodel.cloudrobo_wm.audit12 import (
                FirstStepAudit,
                digest_tensor_mapping,
                write_final_state,
            )

            audit = [None]
            original_engine = official.create_engine

            def audited_create_engine(*engine_args, **engine_kwargs):
                adapter = original_engine(*engine_args, **engine_kwargs)
                if args.audit_final_state:
                    final_adapter[0] = adapter
                rank = int(os.environ.get("RANK", "0"))
                if args.audit_first and (rank == 0 or args.audit_all_parameters):
                    audit[0] = FirstStepAudit(
                        adapter.model, args.output, all_parameters=args.audit_all_parameters, rank=rank
                    )
                return adapter

            official.create_engine = audited_create_engine
            if args.audit_first:
                if args.steps != 1:
                    raise ValueError("The full gradient audit is limited to one step")
                original_forward = official.TrainingStep.forward

                def audited_forward(self, sample):
                    if audit[0] is not None and not audit[0].seen_input:
                        audit[0].record_input(sample)
                    return original_forward(self, sample)

                official.TrainingStep.forward = audited_forward
                original_step = Zero2Adapter.step

                def audited_step(self):
                    if args.audit_final_state:
                        # Native ZeRO-2 has produced reduced FP32 local shards;
                        # step() consumes them and clears _partition_gradients.
                        if self._partition_gradients is None:
                            raise RuntimeError("Missing reduced gradients before the audited step")
                        reduced_gradients[0] = digest_tensor_mapping(
                            {str(i): values for i, values in self._partition_gradients.items()}
                        )
                    result = original_step(self)
                    if audit[0] is not None:
                        audit[0].finish()
                        audit[0] = None
                    return result

                Zero2Adapter.step = audited_step

    def admit_small_topology(topology):
        if topology != expected:
            raise ValueError("Only the documented eight-rank baseline is admitted")

    official.validate_topology = admit_small_topology
    if not experimental:

        def skip_checkpoint(path, adapter, scheduler, sampler, backend, contract, step, nonce, **kwargs):
            if args.audit_final_state and step == args.steps:
                if adapter is not final_adapter[0]:
                    raise RuntimeError("Final-state adapter changed")
                masters = {
                    str(i): master for i, master in enumerate(adapter.engine.optimizer.single_partition_of_fp32_groups)
                }
                write_final_state(
                    adapter.model,
                    masters,
                    adapter.optimizer,
                    args.output,
                    rank=int(os.environ.get("RANK", "0")),
                    step=step,
                    reduced_gradients=reduced_gradients[0],
                )
            return {"skipped": True, "reason": "bounded benchmark avoids a second large checkpoint", "step": step}

        official.save = skip_checkpoint
    arguments = argparse.Namespace(
        config=str(config),
        data=str(args.data),
        assets=str(args.assets),
        weights=str(args.weights),
        weight_manifest=str(release / "configs/initialization.json"),
        output=str(args.output),
        resume=None,
        stop_at=args.steps,
        audit=False,
    )
    if experimental:
        _run_accumulated(args, release, config, cfg, expected)
    else:
        official.run(arguments)


if __name__ == "__main__":
    main()
