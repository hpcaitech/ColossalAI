"""CPU Gloo regression tests for HybridParallelCheckpointIO and MoECheckpointIO."""

from collections import OrderedDict
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from colossalai.checkpoint_io.hybrid_parallel_checkpoint_io import HybridParallelCheckpointIO
from colossalai.checkpoint_io.moe_checkpoint import MoECheckpointIO
from colossalai.interface import ModelWrapper


class _TinyWrapper(ModelWrapper):
    def __init__(self, module: nn.Module):
        super().__init__(module)

    def unwrap(self, unwrap_peft: bool = True):
        del unwrap_peft
        return self.module

    def _force_wait_all_gather(self):
        pass


def _init_gloo(rank: int, world_size: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )


def _check_hybrid_save_unsharded_single_writer(rank: int, world_size: int, rendezvous: str, ckpt_path: str) -> None:
    """Under HSDP (dp=1, replica=2, tp=1, sp=1) or decoupled SP, only one rank may write the file."""
    _init_gloo(rank, world_size, rendezvous)
    try:
        # world_size=4: replica=2 (0,2 vs 1,3), dp=2 (0,1 vs 2,3), tp=1, pp=1, sp=1
        replica_groups = [dist.new_group([0, 2]), dist.new_group([1, 3])]
        dp_groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        tp_group = dist.new_group([rank])
        pp_group = dist.new_group([rank])
        sp_group = dist.new_group([rank])

        io = HybridParallelCheckpointIO(
            dp_group=dp_groups[rank % 2],
            pp_group=pp_group,
            tp_group=tp_group,
            sp_group=sp_group,
            zero_stage=0,
            verbose=False,
            replica_group=replica_groups[rank // 2],
        )

        write_calls = []
        orig_save = HybridParallelCheckpointIO.save_unsharded_model

        class _CountingModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.full((4, 4), float(rank + 1)))

        wrapped = _TinyWrapper(_CountingModule())

        # Intercept save_state_dict to count how many ranks actually write to disk
        import colossalai.checkpoint_io.hybrid_parallel_checkpoint_io as hpio

        orig_save_sd = hpio.save_state_dict

        def _recording_save(state_dict, path, use_safetensors=False):
            write_calls.append((rank, path))
            orig_save_sd(state_dict, path, use_safetensors=use_safetensors)

        hpio.save_state_dict = _recording_save
        try:
            io.save_unsharded_model(wrapped, ckpt_path, gather_dtensor=True, use_safetensors=False, use_async=False)
        finally:
            hpio.save_state_dict = orig_save_sd
            del orig_save

        dist.barrier()
        total_writes = sum(len(x) for x in [None] * 0)
        gathered_writes = [None] * world_size
        dist.all_gather_object(gathered_writes, len(write_calls))
        assert sum(gathered_writes) == 1, f"Expected exactly 1 writer, got {gathered_writes}"
        loaded = torch.load(ckpt_path, weights_only=False)
        expected_val = 1.0  # rank 0 is replica 0, dp 0
        torch.testing.assert_close(loaded["weight"], torch.full((4, 4), expected_val))
    finally:
        dist.destroy_process_group()


def _check_optimizer_gather_and_shard(rank: int, world_size: int, rendezvous: str) -> None:
    _init_gloo(rank, world_size, rendezvous)
    try:
        # 1. TP=2 x ZeRO DP=2 with partition_dim=0 (row-parallel) and partition_dim=1 (col-parallel)
        single_groups = [dist.new_group([r]) for r in range(world_size)]
        single_group = single_groups[rank]
        tp_groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        dp_groups = [dist.new_group([0, 2]), dist.new_group([1, 3])]
        tp_group = tp_groups[rank // 2]
        dp_group = dp_groups[rank % 2]
        tp_rank = dist.get_rank(tp_group)
        dp_rank = dist.get_rank(dp_group)

        for full_shape, tp_shape, part_dim in (
            (torch.Size([16, 8]), torch.Size([8, 8]), 0),
            (torch.Size([8, 16]), torch.Size([8, 8]), 1),
        ):
            torch.manual_seed(100 + tp_rank * 10 + dp_rank)
            tp_numel = tp_shape.numel()
            shard_numel = tp_numel // 2
            local_shard = torch.randn(shard_numel)
            state = OrderedDict(
                [
                    ("step", torch.tensor(7.0)),
                    ("exp_avg", local_shard.clone()),
                    ("exp_avg_sq", local_shard.abs().clone()),
                ]
            )
            working_param = torch.empty(tp_shape)
            gathered = HybridParallelCheckpointIO.gather_from_sharded_optimizer_state(
                state,
                working_param,
                full_shape,
                dp_group=dp_group,
                tp_group=tp_group,
                use_zero=True,
                inplace=False,
                device=torch.device("cpu"),
            )
            # Input state must remain untouched when inplace=False
            assert state["exp_avg"].shape == (shard_numel,)

            # Manual ground-truth gather
            dp_list = [torch.empty_like(local_shard) for _ in range(2)]
            dist.all_gather(dp_list, local_shard, group=dp_group)
            tp_local = torch.stack(dp_list).view(-1)[:tp_numel].reshape(tp_shape)
            tp_list = [torch.empty_like(tp_local) for _ in range(2)]
            dist.all_gather(tp_list, tp_local, group=tp_group)
            expected_full = torch.cat(tp_list, dim=part_dim)

            if tp_rank == 0 and dp_rank == 0:
                torch.testing.assert_close(gathered["exp_avg"], expected_full, rtol=0, atol=0)
                torch.testing.assert_close(gathered["exp_avg_sq"], expected_full.abs(), rtol=0, atol=0)
                torch.testing.assert_close(gathered["step"], torch.tensor(7.0))

            # Round-trip shard back via shard_from_complete_optimizer_state
            dummy_io = HybridParallelCheckpointIO.__new__(HybridParallelCheckpointIO)
            dummy_io.async_writers = []
            dummy_io.tp_size = 2
            dummy_io.tp_rank = tp_rank
            dummy_io.use_zero = True
            dummy_io.global_dp_size = 2
            dummy_io.dp_rank = dp_rank
            complete_for_rank = OrderedDict(
                [("step", torch.tensor(7.0)), ("exp_avg", expected_full.clone()), ("exp_avg_sq", expected_full.abs())]
            )
            sharded = dummy_io.shard_from_complete_optimizer_state(
                complete_for_rank,
                current_shape=tp_shape,
                original_shape=full_shape,
                device=torch.device("cpu"),
                dtype=torch.float32,
                inplace=False,
            )
            torch.testing.assert_close(sharded["exp_avg"], local_shard, rtol=0, atol=0)
            torch.testing.assert_close(sharded["exp_avg_sq"], local_shard.abs(), rtol=0, atol=0)

        # 2. ZeRO-only (tp_size=1) with 1D flat param vs 2D original_shape must not raise IndexError,
        #    and 2D param with tp_size=1 must gather cleanly to 2D original_shape.
        single_tp_group = single_group
        working_1d = torch.empty(tp_numel)
        gathered_zero_1d = HybridParallelCheckpointIO.gather_from_sharded_optimizer_state(
            state,
            working_1d,
            torch.Size([8, 8]),
            dp_group=dp_group,
            tp_group=single_tp_group,
            use_zero=True,
            inplace=False,
            device=torch.device("cpu"),
        )
        assert gathered_zero_1d["exp_avg"].shape == (tp_numel,)
        working_2d = torch.empty(tp_shape)
        gathered_zero_2d = HybridParallelCheckpointIO.gather_from_sharded_optimizer_state(
            state,
            working_2d,
            torch.Size([8, 8]),
            dp_group=dp_group,
            tp_group=single_tp_group,
            use_zero=True,
            inplace=False,
            device=torch.device("cpu"),
        )
        assert gathered_zero_2d["exp_avg"].shape == (8, 8)

        # 3. Padded-vocab TP embedding unpad + repad round-trip (original_shape=(6, 4), padded tp=2 -> (8, 4))
        torch.manual_seed(500 + tp_rank)
        padded_param = torch.empty(4, 4)
        full_unpadded = torch.arange(24, dtype=torch.float32).view(6, 4)
        tp_rank_pad = tp_rank
        tp_chunk = torch.zeros(4, 4, dtype=full_unpadded.dtype)
        src_chunk = full_unpadded[tp_rank_pad * 4 : (tp_rank_pad + 1) * 4]
        tp_chunk[: src_chunk.shape[0]] = src_chunk
        pad_state = OrderedDict([("exp_avg", tp_chunk.clone())])
        gathered_pad = HybridParallelCheckpointIO.gather_from_sharded_optimizer_state(
            pad_state,
            padded_param,
            torch.Size([6, 4]),
            dp_group=single_group,
            tp_group=tp_group,
            use_zero=False,
            inplace=False,
            device=torch.device("cpu"),
        )
        if tp_rank_pad == 0:
            torch.testing.assert_close(gathered_pad["exp_avg"], full_unpadded, rtol=0, atol=0)
        # Ensure inplace=False did not mutate caller's padded tensor
        torch.testing.assert_close(pad_state["exp_avg"], tp_chunk, rtol=0, atol=0)

        dummy_io.tp_size = 2
        dummy_io.tp_rank = tp_rank
        dummy_io.use_zero = False
        hybrid_sharded_pad = dummy_io.shard_from_complete_optimizer_state(
            OrderedDict([("exp_avg", full_unpadded.clone())]),
            current_shape=torch.Size([4, 4]),
            original_shape=torch.Size([6, 4]),
            device=torch.device("cpu"),
            dtype=torch.float32,
            inplace=False,
        )
        torch.testing.assert_close(hybrid_sharded_pad["exp_avg"], tp_chunk, rtol=0, atol=0)

        # MoECheckpointIO gather + shard round-trip on padded-vocab TP param
        moe_io = MoECheckpointIO.__new__(MoECheckpointIO)
        moe_io.async_writers = []
        moe_io.tp_size = 2
        moe_io.tp_rank = tp_rank
        moe_io.tp_group = tp_group
        moe_io.global_dp_group = single_group
        moe_io.global_dp_rank = 0
        moe_io.global_dp_size = 1
        moe_io.moe_dp_group = None
        moe_io.moe_dp_rank = 0
        moe_io.moe_dp_size = 1
        moe_io.use_zero = False

        moe_gathered = moe_io.gather_from_sharded_optimizer_state(
            pad_state,
            padded_param,
            torch.Size([6, 4]),
            global_dp_group=moe_io.global_dp_group,
            tp_group=tp_group,
            use_zero=False,
            inplace=False,
            is_moe_param=False,
            device=torch.device("cpu"),
        )
        if tp_rank == 0:
            torch.testing.assert_close(moe_gathered["exp_avg"], full_unpadded, rtol=0, atol=0)
        moe_sharded = moe_io.shard_from_complete_optimizer_state(
            OrderedDict([("exp_avg", full_unpadded.clone())]),
            current_shape=torch.Size([4, 4]),
            original_shape=torch.Size([6, 4]),
            device=torch.device("cpu"),
            inplace=False,
            is_moe_param=False,
        )
        torch.testing.assert_close(moe_sharded["exp_avg"], tp_chunk, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_hybrid_save_unsharded_single_writer(tmp_path):
    ckpt_path = str(tmp_path / "model_unsharded.pt")
    mp.spawn(
        _check_hybrid_save_unsharded_single_writer,
        args=(4, (tmp_path / "rdzv_hsd").as_uri(), ckpt_path),
        nprocs=4,
    )


def test_optimizer_gather_and_shard(tmp_path):
    mp.spawn(
        _check_optimizer_gather_and_shard,
        args=(4, (tmp_path / "rdzv_opt").as_uri()),
        nprocs=4,
    )
