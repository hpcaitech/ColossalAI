from functools import partial

import pytest
import torch

from colossalai.zero.gemini import gemini_ddp


@pytest.mark.parametrize("transpose", [True, False])
def test_gemini_leaf_grad_is_reduced_then_released(transpose):
    # CPU autograd exercises the same leaf accumulation bookkeeping without requiring a device runner.
    p = torch.nn.Parameter(torch.ones(2, 3))
    reduced = []

    def reduce_grad(gradient):
        assert gradient is p.grad
        reduced.append(gradient.clone())

    handle = p.register_post_accumulate_grad_hook(partial(gemini_ddp._reduce_accumulated_grad, reduce=reduce_grad))
    for step in (1, 2):
        data = torch.arange(6, dtype=p.dtype) + step
        gradient = data.view(3, 2).t() if transpose else data.view_as(p)
        (p * 1).backward(gradient)
        torch.testing.assert_close(reduced[-1], gradient)
        assert p.grad is None
    assert len(reduced) == 2
    handle.remove()
    p.sum().backward()
    torch.testing.assert_close(p.grad, torch.ones_like(p))


def test_gemini_leaf_grad_is_released_on_reducer_error():
    p = torch.nn.Parameter(torch.ones(2))

    def fail(grad):
        raise RuntimeError("reduce failed")

    p.register_post_accumulate_grad_hook(partial(gemini_ddp._reduce_accumulated_grad, reduce=fail))
    with pytest.raises(RuntimeError, match="reduce failed"):
        p.sum().backward()
    assert p.grad is None


def _run_reduce(rank, world_size, port, precision, enable_async_reduce, enable_gradient_accumulation):
    import colossalai
    from colossalai.accelerator import get_accelerator
    from colossalai.booster import Booster
    from colossalai.booster.plugin import GeminiPlugin
    from colossalai.nn.optimizer import HybridAdam
    from tests.kit.numerics.scenarios._distributed import destroy_worker_process_group

    accelerator = get_accelerator()
    accelerator.set_device(rank)
    colossalai.launch(rank=rank, world_size=world_size, host="localhost", port=port, local_rank=rank)
    original_hook = gemini_ddp._reduce_accumulated_grad
    post_hook_calls = {}

    def tracked_post_hook(param, *, reduce):
        # Observe the real registration path without retaining gradient tensors.
        assert param.grad is not None
        assert param.grad.untyped_storage().nbytes() > 0
        post_hook_calls[id(param)] = post_hook_calls.get(id(param), 0) + 1
        original_hook(param, reduce=reduce)

    gemini_ddp._reduce_accumulated_grad = tracked_post_hook
    try:
        plugin = GeminiPlugin(
            precision=precision,
            # Weight and bias share a chunk. The rank boundary cuts through weight.
            chunk_config_dict={world_size: {"chunk_size": 6, "keep_gathered": False}},
            placement_policy="static",
            shard_param_frac=1.0,
            offload_optim_frac=1.0,
            enable_async_reduce=enable_async_reduce,
            enable_gradient_accumulation=enable_gradient_accumulation,
            initial_scale=1,
            min_scale=1,
        )
        model = torch.nn.Linear(2, 2, bias=True)
        with torch.no_grad():
            model.weight.fill_(1)
            model.bias.fill_(1)
        booster = Booster(plugin=plugin)
        # Exact sign updates make both FP32 masters and low-precision weights checkable.
        optimizer = HybridAdam(model.parameters(), lr=0.125, betas=(0.0, 0.0), eps=0, weight_decay=0)
        model, optimizer, *_ = booster.boost(model, optimizer)
        parameter_ids = {id(p) for p in model.fp16_params}
        assert len(parameter_ids) == 2
        accumulation_steps = 2 if enable_gradient_accumulation else 1
        device = accelerator.get_current_device()
        backward_count = 0
        for step, sign in enumerate((1.0, -1.0)):
            for microbatch in range(accumulation_steps):
                # Distinct microbatches detect lost gradients and repeated DP averaging.
                x = torch.tensor([[1.0 + rank + 2 * microbatch, 2.0]], device=device)
                output = model(x)
                # Inspect actual working-weight use, independently of master-based state_dict export.
                weight_before_step = 1.0 if step == 0 else 0.875
                expected_output = weight_before_step * (4 + rank + 2 * microbatch)
                torch.testing.assert_close(
                    output.float(), torch.full_like(output.float(), expected_output), atol=0, rtol=0
                )
                loss = sign * output.float().sum() / accumulation_steps
                booster.backward(loss, optimizer)
                backward_count += 1
                assert set(post_hook_calls) == parameter_ids
                assert all(count == backward_count for count in post_hook_calls.values())
                assert all(p.grad is None for p in model.fp16_params)
            optimizer.step()

            first_column = 1.5 + accumulation_steps - 1
            global_gradient = sign * torch.tensor([first_column, 2.0, first_column, 2.0, 1.0, 1.0], dtype=torch.float32)
            expected_local = global_gradient.chunk(world_size)[rank]
            fake_params = [p for group in optimizer.optim.param_groups for p in group["params"]]
            # Rank 0 has one optimizer parameter; rank 1 has weight and bias slices.
            states = [optimizer.optim.state[p] for p in fake_params]
            assert all(state["exp_avg"].device.type == "cpu" for state in states)
            average = torch.cat([state["exp_avg"].reshape(-1) for state in states])
            square_average = torch.cat([state["exp_avg_sq"].reshape(-1) for state in states])
            torch.testing.assert_close(average, expected_local, atol=0, rtol=0)
            torch.testing.assert_close(square_average, expected_local.square(), atol=0, rtol=0)

            expected_weight = 0.875 if step == 0 else 1.0
            chunk = model.chunk_manager.get_chunk(model.fp16_params[0])
            master = chunk.paired_chunk.payload
            assert master.device.type == "cpu"
            torch.testing.assert_close(master, torch.full_like(master, expected_weight), atol=0, rtol=0)
            calls_before_materialization = dict(post_hook_calls)
            with torch.no_grad():
                actual = model(torch.tensor([[1.0, 2.0]], device=device))
            torch.testing.assert_close(
                actual.float(), torch.full_like(actual.float(), 4 * expected_weight), atol=0, rtol=0
            )
            assert post_hook_calls == calls_before_materialization
            # Check export after public forward materializes working weights. This does not
            # validate immediate post-step checkpointing before lazy working-weight refresh.
            # With chunk reuse enabled, exports are converted from the FP32 masters.
            exported_state = model.state_dict(only_rank_0=False)
            for value in exported_state.values():
                torch.testing.assert_close(value, torch.full_like(value, expected_weight), atol=0, rtol=0)
    finally:
        gemini_ddp._reduce_accumulated_grad = original_hook
        destroy_worker_process_group()


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
@pytest.mark.parametrize("enable_async_reduce", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("enable_gradient_accumulation", [False, True], ids=["single", "accumulate"])
def test_gemini_reduces_real_gradient_shards(precision, enable_async_reduce, enable_gradient_accumulation):
    from colossalai.accelerator import get_accelerator
    from colossalai.testing import spawn

    accelerator = get_accelerator()
    if accelerator.name not in ("cuda", "npu") or accelerator.device_count() < 2:
        pytest.skip("requires two CUDA or NPU devices")
    spawn(
        _run_reduce,
        2,
        precision=precision,
        enable_async_reduce=enable_async_reduce,
        enable_gradient_accumulation=enable_gradient_accumulation,
    )
