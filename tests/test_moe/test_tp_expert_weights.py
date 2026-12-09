from datetime import timedelta
from time import monotonic

import torch

from colossalai.moe._expert_tp import merge_expert_shards, split_expert_weight
from colossalai.utils.distributed import destroy_worker_process_group


def test_tp2_swiglu_pairing_forward_and_backward():
    torch.manual_seed(3)
    x, gate_up, down = [
        torch.randn(shape, dtype=torch.float64, requires_grad=True) for shape in ((3, 5), (1, 8, 5), (1, 5, 4))
    ]

    def expert(tokens, w1, w2):
        gate, up = (tokens @ w1[0].T).chunk(2, dim=-1)
        return (torch.nn.functional.silu(gate) * up) @ w2[0].T

    gate_parts, down_parts = [], []
    for rank in range(2):
        gate = split_expert_weight(gate_up.detach(), rank, 2, True).requires_grad_()
        output = split_expert_weight(down.detach(), rank, 2, False).requires_grad_()
        start = 2 * rank
        assert torch.equal(gate[:, :2], gate_up[:, start : start + 2])
        assert torch.equal(gate[:, 2:], gate_up[:, 4 + start : 6 + start])
        assert torch.equal(output, down[:, :, start : start + 2])
        gate_parts.append(gate)
        down_parts.append(output)

    full = expert(x, gate_up, down)
    local_x = x.detach().clone().requires_grad_()
    merged = sum(expert(local_x, w1, w2) for w1, w2 in zip(gate_parts, down_parts))
    torch.testing.assert_close(merged, full)
    grad = torch.randn_like(full)
    full.backward(grad)
    merged.backward(grad)
    torch.testing.assert_close(x.grad, local_x.grad)
    for param, parts, fused in ((gate_up, gate_parts, True), (down, down_parts, False)):
        assert torch.equal(merge_expert_shards(parts, fused), param)
        torch.testing.assert_close(merge_expert_shards([part.grad for part in parts], fused), param.grad)


def _run_distributed_tp(rank, rendezvous):
    import torch.distributed as dist

    from colossalai.moe import EPMoELayer, ReferenceExperts

    dist.init_process_group(
        "gloo", store=dist.FileStore(rendezvous, 2), rank=rank, world_size=2, timeout=timedelta(seconds=40)
    )
    try:
        singleton_groups = [dist.new_group([i]) for i in range(2)]
        kwargs = dict(
            num_experts=3,
            hidden_size=4,
            intermediate_size=6,
            ep_group=singleton_groups[rank],
            experts=ReferenceExperts(),
            dtype=torch.float64,
            combine_mode="hf_eager",
        )
        torch.manual_seed(51)
        baseline = EPMoELayer(**kwargs)
        layer = EPMoELayer(**kwargs, tp_group=dist.group.WORLD)
        layer.load_state_dict(baseline.state_dict())
        rows = torch.tensor([[0, 2], [2, 0]])  # expert 1 is cold on both ranks
        weights = torch.tensor([[0.8, 0.2], [0.65, 0.35]], dtype=torch.float64, requires_grad=True)
        x = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
        ref_x = x.detach().clone().requires_grad_()
        ref_w = weights.detach().clone().requires_grad_()
        pred = layer(x, rows, weights)
        target = baseline(ref_x, rows, ref_w)
        torch.testing.assert_close(pred, target)
        grad = torch.randn_like(pred)
        pred.backward(grad)
        target.backward(grad)
        torch.testing.assert_close(x.grad, ref_x.grad)
        torch.testing.assert_close(weights.grad, ref_w.grad)
        for p, global_p in zip(layer.parameters(), baseline.parameters()):
            assert torch.equal(p.gather_fn(p.detach()), global_p)
            torch.testing.assert_close(p.gather_fn(p.grad), global_p.grad)
    finally:
        destroy_worker_process_group()


def test_shared_experts_tensor_parallel(tmp_path):
    rendezvous = str(tmp_path / "gloo")
    workers = torch.multiprocessing.spawn(_run_distributed_tp, args=(rendezvous,), nprocs=2, join=False)
    deadline = monotonic() + 90
    try:
        while not workers.join(timeout=5):
            if monotonic() >= deadline:
                raise TimeoutError("TP workers did not finish the two-rank Gloo comparison")
    finally:
        for worker in workers.processes:
            if worker.is_alive():
                worker.terminate()
            worker.join()
