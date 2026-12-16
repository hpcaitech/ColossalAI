"""Export trained Qwen3-30B-A3B TP2/DP4 BF16 weights in the original HF layout."""

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

import checkpoint_hf as hf

require = hf.require
TENSORS, SHARDS, PAYLOAD = 18_867, 16, 61_064_245_248


def build_plan(entries, parameters, experts):
    """Map each live local Parameter to all original HF tensors it contributes to."""
    plan = defaultdict(list)
    for key in sorted(entries):
        match = hf.EXPERT.fullmatch(key)
        if match:
            parent, number, projection = match.groups()
            idx = int(number)
            require(0 <= idx < experts, f"Invalid expert number in {key}")
            fused = projection != "down_proj"
            param = f"{parent}.gate_up_proj" if fused else f"{parent}.down_proj"
            plan[param].append((key, idx, projection))
        else:
            plan[key].append((key, None, None))
    require(set(plan) == parameters, "Live parameters differ from HF index")
    for name, destinations in plan.items():
        if destinations[0][1] is not None:
            require(
                len(destinations) == experts * (2 if name.endswith(".gate_up_proj") else 1),
                f"Incomplete expert coverage for {name}",
            )
    return plan


def write_pair(name, left, right, destinations, entries, handles, hashes):
    """Rebuild one HF tensor at a time on CPU. Expert pair inputs are the packed local Parameters."""
    import torch

    require(
        left.device.type == right.device.type == "cpu"
        and left.dtype == right.dtype == torch.bfloat16
        and left.shape == right.shape,
        f"Bad trained shard pair for {name}",
    )
    for key, expert, projection in destinations:
        filename, shape, offset, length = entries[key]
        if expert is not None:
            if projection == "down_proj":
                value = torch.cat((left[expert], right[expert]), dim=1)
            else:
                half = 0 if projection == "gate_proj" else 1
                value = torch.cat((left[expert].chunk(2, 0)[half], right[expert].chunk(2, 0)[half]), dim=0)
        elif name.endswith(
            (
                ".q_proj.weight",
                ".k_proj.weight",
                ".v_proj.weight",
                "embed_tokens.weight",
                "lm_head.weight",
                ".gate_proj.weight",
                ".up_proj.weight",
            )
        ):
            value = torch.cat((left, right), dim=0)
        elif name.endswith((".o_proj.weight", ".down_proj.weight")):
            value = torch.cat((left, right), dim=1)
        else:
            require(left.shape == tuple(shape) and torch.equal(left, right), f"TP replicas differ for {key}")
            value = left
        require(list(value.shape) == shape and value.numel() * 2 == length, f"Rebuilt shape mismatch for {key}")
        data = memoryview(value.contiguous().view(torch.uint8).numpy()).cast("B")
        writer = handles[filename]
        writer.seek(offset)
        require(writer.write(data) == length, f"Short write for {key}")
        hashes[key] = hashlib.sha256(data).hexdigest()


def sampled_updates(src, final_dir, entries, receipts):
    """Compare actual BF16 payloads against the frozen source, spanning dense and expert tensors."""
    import torch

    samples = {}
    names = ["model.norm.weight", "model.layers.0.self_attn.q_proj.weight"]
    names.extend(
        f"model.layers.{layer}.mlp.experts.{expert}.{proj}_proj.weight"
        for layer, expert in ((0, 0), (0, 127), (47, 63))
        for proj in ("gate", "up", "down")
    )
    for key in names:
        filename, shape, offset, length = entries[key]

        def read(folder):
            with (folder / filename).open("rb") as f:
                f.seek(offset)
                data = bytearray(f.read(length))
            require(len(data) == length, f"Truncated sample {key}")
            return data

        old, new = read(src), read(final_dir)
        now_sha = hashlib.sha256(new).hexdigest()
        require(now_sha == receipts[key], f"Trained tensor sample differs for {key}")
        before = torch.frombuffer(old, dtype=torch.bfloat16)
        after = torch.frombuffer(new, dtype=torch.bfloat16)
        require(torch.isfinite(before).all() and torch.isfinite(after).all(), f"Nonfinite weights in {key}")
        samples[key] = dict(
            shape=shape,
            compared_elements=after.numel(),
            changed=int((before != after).sum()),
            original_sha256=hashlib.sha256(old).hexdigest(),
            trained_sha256=now_sha,
        )
    require(any(s["changed"] for k, s in samples.items() if ".experts." in k), "No sampled expert weights changed")
    require(any(s["changed"] for k, s in samples.items() if ".experts." not in k), "No sampled dense weights changed")
    return samples


def verify_checkpoint(model_dir):
    result = hf.verify_checkpoint(Path(model_dir))
    require(
        (result["tensor_count"], result["shards"], result["tensor_bytes"]) == (TENSORS, SHARDS, PAYLOAD),
        "Unexpected real Qwen3 checkpoint inventory",
    )
    manifest = hf.load(Path(model_dir) / hf.MANIFEST)
    require(
        (manifest["tp_size"], manifest["dp_size"], manifest["writer_pair"]) == (2, 4, [0, 1]),
        "Unexpected TP/DP export metadata",
    )
    result["changed_weight_samples"] = manifest["changed_weight_samples"]
    return result


def export_model(model, plugin, config, model_path, out_dir, step=50):
    import torch
    import torch.distributed as dist

    from colossalai.utils.distributed import destroy_worker_process_group

    src, out = Path(model_path).resolve(), Path(out_dir).resolve()
    require(
        step == 50 and dist.get_world_size() == 8 and config.num_experts == 128,
        "Export requires Qwen3-30B-A3B TP2/DP4 at completed step 50",
    )
    require(src != out and src not in out.parents, "Output must be outside the original model")
    rank = dist.get_rank()
    require(
        dist.get_process_group_ranks(plugin.tp_group) == [rank // 2 * 2, rank // 2 * 2 + 1]
        and dist.get_process_group_ranks(plugin.mixed_dp_group) == list(range(rank % 2, 8, 2))
        and dist.get_world_size(plugin.ep_group) == 1,
        "Unexpected training groups",
    )
    # Gloo moves working-weight snapshots on CPU. No NPU all-gather or full-model state_dict.
    timeout = timedelta(minutes=45)
    all_cpu = dist.new_group(list(range(8)), backend="gloo", timeout=timeout)
    pair = dist.new_group([0, 1], backend="gloo", timeout=timeout)
    partial, final = out / "model.partial", out / "model"

    def together(group, action):
        try:
            result, error = action(), None
        except Exception as exc:
            result, error = None, exc
        failed = torch.tensor(int(error is not None), dtype=torch.int32)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=group)
        if failed.item():
            if error is not None:
                raise error
            raise RuntimeError("TP2 checkpoint failed on another rank")
        return result

    try:
        entries, headers = together(all_cpu, lambda: hf.read_layout(src))
        require(
            (len(entries), len(headers), sum(x[3] for x in entries.values())) == (TENSORS, SHARDS, PAYLOAD),
            "Source does not match the real HF model inventory",
        )

        def prepare():
            if rank != 0:
                return
            require(not final.exists() and not final.is_symlink(), "Final model already exists")
            partial.mkdir(exist_ok=False)
            for filename, header in headers.items():
                with (partial / filename).open("xb") as writer:
                    writer.write(header)
                    writer.truncate((src / filename).stat().st_size)
            for name in (*hf.METADATA, hf.INDEX):
                shutil.copyfile(src / name, partial / name)

        together(all_cpu, prepare)

        def write():
            if rank > 1:
                return
            params = dict(model.unwrap().named_parameters())
            plan = together(pair, lambda: build_plan(entries, set(params), config.num_experts))
            receipts = {}
            with ExitStack() as files, torch.no_grad():
                handles = together(
                    pair,
                    lambda: (
                        {name: files.enter_context((partial / name).open("r+b", buffering=0)) for name in headers}
                        if rank == 0
                        else {}
                    ),
                )
                for name in sorted(plan):
                    # Move one packed parameter at a time, bound host peak, and validate allocations
                    # on both ranks before starting the matching Gloo send/recv.
                    def snapshot():
                        p = params[name]
                        local = p.data.to("cpu").contiguous()
                        require(local.dtype == torch.bfloat16, f"Wrong working dtype for {name}")
                        return local, torch.empty_like(local) if rank == 0 else None

                    local, peer = together(pair, snapshot)
                    if rank == 0:
                        dist.recv(peer.view(torch.uint8), src=1, group=pair)
                    else:
                        dist.send(local.view(torch.uint8), dst=0, group=pair)
                    together(
                        pair,
                        lambda: (
                            write_pair(name, local, peer, plan[name], entries, handles, receipts) if rank == 0 else None
                        ),
                    )
                    del local, peer
            if rank == 0:
                hf.dump(out / "checkpoint-tensor-sha256.json", receipts)

        together(all_cpu, write)

        def publish():
            if rank != 0:
                return
            receipt = out / "checkpoint-tensor-sha256.json"
            hashes = hf.load(receipt)
            manifest = hf.build_manifest(partial, entries, headers, hashes, step)
            manifest.update(
                tp_size=2,
                dp_size=4,
                writer_pair=[0, 1],
                tensor_receipts_sha256=hf.digest(receipt)["sha256"],
                changed_weight_samples=sampled_updates(src, partial, entries, hashes),
            )
            hf.dump(partial / hf.MANIFEST, manifest)
            require(not final.exists() and not final.is_symlink(), "Final model already exists")
            partial.rename(final)

        together(all_cpu, publish)
        return final
    finally:
        if rank in (0, 1):
            destroy_worker_process_group(pair)
        destroy_worker_process_group(all_cpu)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify"])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = verify_checkpoint(args.model)
    if args.out:
        require(
            args.out.resolve() != args.model.resolve() and args.model.resolve() not in args.out.resolve().parents,
            "Place the verification result outside the model",
        )
        hf.dump(args.out, result)
    print(json.dumps(result))
