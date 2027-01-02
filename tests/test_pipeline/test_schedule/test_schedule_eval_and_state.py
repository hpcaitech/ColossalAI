"""CPU Gloo regression tests for pipeline schedules (1F1B, Interleaved, ZeroBubble) and WeightGradStore."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from colossalai.cluster import ProcessGroupMesh
from colossalai.pipeline.schedule.interleaved_pp import InterleavedSchedule
from colossalai.pipeline.schedule.one_f_one_b import OneForwardOneBackwardSchedule
from colossalai.pipeline.schedule.v_schedule import ScheduledNode
from colossalai.pipeline.schedule.zero_bubble_pp import ZeroBubbleVPipeScheduler
from colossalai.pipeline.stage_manager import PipelineStageManager
from colossalai.pipeline.weight_grad_store import WeightGradStore


class _StageModule(nn.Module):
    def __init__(self, is_first: bool, is_last: bool, hidden_size: int = 8):
        super().__init__()
        self.is_first = is_first
        self.is_last = is_last
        self.lin = nn.Linear(hidden_size, hidden_size)
        if is_first:
            self.emb = nn.Linear(hidden_size, hidden_size)
        if is_last:
            self.head = nn.Linear(hidden_size, hidden_size)

    def forward(self, x=None, hidden=None, stage_index=None):
        h = self.emb(x) if self.is_first else hidden
        h = self.lin(h)
        if self.is_last:
            return {"out": self.head(h)}
        return {"hidden": h}


class _DummyOptimizer:
    def backward(self, loss):
        loss.backward()

    def backward_by_grad(self, tensors, grads, inputs=None, retain_graph=False):
        del inputs
        if not isinstance(tensors, (list, tuple)):
            tensors = [tensors]
            grads = [grads]
        pairs = [(t, g) for t, g in zip(tensors, grads) if isinstance(t, torch.Tensor)]
        if pairs:
            torch.autograd.backward(
                [p[0] for p in pairs],
                [p[1] for p in pairs],
                retain_graph=retain_graph,
            )


def _criterion(output_obj, micro_batch):
    del micro_batch
    return (next(iter(output_obj.values())) ** 2).mean()


def _init_gloo(rank: int, world_size: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )


def _check_pipeline_schedules(rank: int, world_size: int, rendezvous: str) -> None:
    _init_gloo(rank, world_size, rendezvous)
    try:
        pg_mesh = ProcessGroupMesh(world_size)

        # 1. 1F1B: train -> eval with remainder batch -> train preserves num_microbatches,
        #    last_batch_size, and enable_metadata_cache.
        sm_1f1b = PipelineStageManager(pg_mesh, pipeline_axis=0)
        torch.manual_seed(10 + rank)
        model_1f1b = _StageModule(sm_1f1b.is_first_stage(), sm_1f1b.is_last_stage())
        sched_1f1b = OneForwardOneBackwardSchedule(sm_1f1b, num_microbatches=4, enable_metadata_cache=True)
        opt_1f1b = _DummyOptimizer()

        res1 = sched_1f1b.forward_backward_step(
            model_1f1b, iter([{"x": torch.ones(8, 8)}]), _criterion, opt_1f1b, return_loss=True, return_outputs=True
        )
        if sm_1f1b.is_last_stage():
            assert res1["outputs"]["out"].shape == (8, 8)
            assert torch.isfinite(res1["loss"])

        # Same-size eval keeps metadata cache warm
        with torch.no_grad():
            res_eval_same = sched_1f1b.forward_backward_step(
                model_1f1b, iter([{"x": torch.ones(8, 8)}]), _criterion, None, return_loss=True, return_outputs=True
            )
        if sm_1f1b.is_last_stage():
            assert res_eval_same["outputs"]["out"].shape == (8, 8)
            torch.testing.assert_close(res_eval_same["loss"], res1["loss"])
        assert sched_1f1b.enable_metadata_cache is True

        # Remainder/different-size eval preserves training num_microbatches & last_batch_size
        with torch.no_grad():
            res_eval = sched_1f1b.forward_backward_step(
                model_1f1b, iter([{"x": torch.ones(5, 8)}]), _criterion, None, return_loss=True, return_outputs=True
            )
        if sm_1f1b.is_last_stage():
            assert res_eval["outputs"]["out"].shape == (5, 8)
            assert torch.isfinite(res_eval["loss"])

        assert sched_1f1b.num_microbatches == 4
        assert sched_1f1b.last_batch_size == 8

        res2 = sched_1f1b.forward_backward_step(
            model_1f1b, iter([{"x": torch.ones(8, 8)}]), _criterion, opt_1f1b, return_loss=True
        )
        if sm_1f1b.is_last_stage():
            torch.testing.assert_close(res2["loss"], res1["loss"])

        # 2. Interleaved: train -> eval with remainder batch -> train, non-mutating forward_step,
        #    and final async P2P send handles awaited cleanly (requires world_size >= 4 for V-ring).
        if world_size >= 4:
            sm_i = PipelineStageManager(pg_mesh, pipeline_axis=0, enable_interleave=True, num_model_chunks=2)
            sm_i.stage_indices = sm_i.get_stage_index([1] * (world_size * 2))
            torch.manual_seed(20 + rank)
            chunk_list = []
            for c in range(2):
                with sm_i.switch_model_chunk_id(c):
                    chunk_list.append(_StageModule(sm_i.is_first_stage(), sm_i.is_last_stage()))
            chunks_i = nn.ModuleList(chunk_list)
            sched_i = InterleavedSchedule(sm_i, num_model_chunks=2, num_microbatch=4, enable_metadata_cache=True)
            opt_i = _DummyOptimizer()

            res_i1 = sched_i.forward_backward_step(
                chunks_i, iter([{"x": torch.ones(8, 8)}]), _criterion, opt_i, return_loss=True, return_outputs=True
            )
            with torch.no_grad():
                res_i_same = sched_i.forward_backward_step(
                    chunks_i, iter([{"x": torch.ones(8, 8)}]), _criterion, None, return_loss=True
                )
            assert sched_i.enable_metadata_cache is True

            with torch.no_grad():
                res_ie = sched_i.forward_backward_step(
                    chunks_i, iter([{"x": torch.ones(7, 8)}]), _criterion, None, return_loss=True, return_outputs=True
                )
            res_i2 = sched_i.forward_backward_step(
                chunks_i, iter([{"x": torch.ones(8, 8)}]), _criterion, opt_i, return_loss=True
            )
            if sm_i.is_last_stage(ignore_chunk=True):
                assert res_i1["outputs"]["out"].shape == (8, 8)
                assert res_ie["outputs"]["out"].shape == (7, 8)
                torch.testing.assert_close(res_i_same["loss"], res_i1["loss"])
                torch.testing.assert_close(res_i2["loss"], res_i1["loss"])
            assert sched_i.num_microbatch == 4
            assert sched_i.last_batch_size == 8

            # Verify forward_step does not mutate caller's input_obj dict in-place
            sm_mut = PipelineStageManager(pg_mesh, pipeline_axis=0, enable_interleave=True, num_model_chunks=2)
            sm_mut.stage_indices = sm_mut.get_stage_index([1] * (world_size * 2))
            sched_mut = InterleavedSchedule(sm_mut, num_model_chunks=2, num_microbatch=2)
            sched_mut.forward_only = True
            sched_mut.load_batch(iter([{"x": torch.ones(8, 8)}]))
            orig_input = {"hidden": torch.ones(2, 8)}
            sched_mut.forward_step(chunks_i[0], 0, orig_input, _criterion)
            assert "stage_index" not in orig_input

        # 3. ZeroBubbleVPipeScheduler: run_forward_only uses stage-indexed schedule, waits handles,
        #    does not mutate input_obj, and leaves buffers empty (tested on 2-stage V-schedule).
        if world_size == 2:
            sm_z = PipelineStageManager(
                pg_mesh, pipeline_axis=0, enable_interleave=True, use_zbv=True, num_model_chunks=2
            )
            sm_z.stage_indices = sm_z.get_stage_index([1] * (world_size * 2))

            # Build a 2-stage V forward-only schedule with P2P communication:
            # Stage 0: F(chunk=0) -> SEND_FORWARD(chunk=0) -> RECV_FORWARD(chunk=1) -> F(chunk=1)
            # Stage 1: RECV_FORWARD(chunk=0) -> F(chunk=0) -> F(chunk=1) -> SEND_FORWARD(chunk=1)
            z_fwd_schedule = [
                [
                    ScheduledNode("F", chunk=0, stage=0, minibatch=0),
                    ScheduledNode("SEND_FORWARD", chunk=0, stage=0, minibatch=0),
                    ScheduledNode("RECV_FORWARD", chunk=1, stage=0, minibatch=0),
                    ScheduledNode("F", chunk=1, stage=0, minibatch=0),
                    ScheduledNode("F", chunk=0, stage=0, minibatch=1),
                    ScheduledNode("SEND_FORWARD", chunk=0, stage=0, minibatch=1),
                    ScheduledNode("RECV_FORWARD", chunk=1, stage=0, minibatch=1),
                    ScheduledNode("F", chunk=1, stage=0, minibatch=1),
                ],
                [
                    ScheduledNode("RECV_FORWARD", chunk=0, stage=1, minibatch=0),
                    ScheduledNode("F", chunk=0, stage=1, minibatch=0),
                    ScheduledNode("F", chunk=1, stage=1, minibatch=0),
                    ScheduledNode("SEND_FORWARD", chunk=1, stage=1, minibatch=0),
                    ScheduledNode("RECV_FORWARD", chunk=0, stage=1, minibatch=1),
                    ScheduledNode("F", chunk=0, stage=1, minibatch=1),
                    ScheduledNode("F", chunk=1, stage=1, minibatch=1),
                    ScheduledNode("SEND_FORWARD", chunk=1, stage=1, minibatch=1),
                ],
            ]

            class _ZModel(nn.Module):
                def __init__(self, stage_indices):
                    super().__init__()
                    self.stage_indices = stage_indices
                    self.c0 = nn.Linear(8, 8)
                    self.c1 = nn.Linear(8, 8)

                def forward(self, x=None, hidden_states=None, stage_index=None):
                    inp = x if hidden_states is None else hidden_states
                    layer = self.c0 if stage_index == self.stage_indices[0] else self.c1
                    return {"hidden_states": layer(inp)}

            z_model = _ZModel(sm_z.stage_indices)
            sched_z = ZeroBubbleVPipeScheduler(
                sm_z, schedule=z_fwd_schedule, num_model_chunks=2, num_microbatch=2, enable_metadata_cache=True
            )
            # Verify forward_step does not mutate caller dict
            sched_z.forward_only = True
            sched_z.load_batch(iter([{"x": torch.ones(4, 8)}]))
            orig_z_input = {"hidden_states": torch.ones(2, 8)}
            sched_z.forward_step(z_model, 0, {"x": torch.ones(2, 8)}, orig_z_input, _criterion)
            assert "stage_index" not in orig_z_input

            with torch.no_grad():
                res_ze = sched_z.forward_backward_step(
                    z_model, iter([{"x": torch.ones(4, 8)}]), _criterion, None, return_loss=True, return_outputs=True
                )
            sched_z.assert_buffer_empty()
            assert len(sched_z.wait_handles) == 0
            if sm_z.is_first_stage(ignore_chunk=True):
                assert res_ze["outputs"]["hidden_states"].shape == (4, 8)
                assert torch.isfinite(res_ze["loss"])
    finally:
        dist.destroy_process_group()


def test_weight_grad_store_dynamic_chunks_and_clear():
    WeightGradStore.clear()
    try:
        w = nn.Parameter(torch.ones(4, 4))
        calls = []

        def fn(inp, grad_out, w_grad=None):
            del inp, grad_out
            calls.append(w_grad is not None)

        for chunk in range(4):
            WeightGradStore.put(torch.ones(2), torch.ones(2), w, fn)
            WeightGradStore.flush(chunk=chunk)

        for chunk in range(4):
            WeightGradStore.pop(chunk=chunk)
        assert len(calls) == 4

        with pytest.raises(IndexError):
            WeightGradStore.flush(chunk=-1)

        WeightGradStore.put(torch.ones(2), torch.ones(2), w, fn)
        WeightGradStore.flush(chunk=2)
        WeightGradStore.put(torch.ones(2), torch.ones(2), w, fn)
        WeightGradStore.clear()
        assert len(WeightGradStore.cache) == 0
        with pytest.raises(Exception, match="Pop empty queue"):
            WeightGradStore.pop(chunk=2)
    finally:
        WeightGradStore.clear()


@pytest.mark.parametrize("world_size", [2, 4])
def test_pipeline_schedules_eval_and_state(world_size, tmp_path):
    mp.spawn(
        _check_pipeline_schedules,
        args=(world_size, (tmp_path / f"rdzv_pp_ws{world_size}").as_uri()),
        nprocs=world_size,
    )
