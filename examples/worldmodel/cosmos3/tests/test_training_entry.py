"""CPU contracts for the online SFT entry, including real accumulated optimizer updates."""

import json
import time
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from colossalai.shardformer.layer.two_way_attn import TwoWayPackedMeta
from examples.worldmodel.cosmos3 import train_sft as entry
from examples.worldmodel.cosmos3.runtime import AccumulationWindow, resolve_attention_backend, resolve_compile_backend

_parse_args = entry.parse_args


def args(*extra):
    return _parse_args(["--data", "/data", "--checkpoint", "/checkpoint", *extra])


def test_aligned_defaults_and_legacy_aliases():
    baseline = args()
    assert baseline.vae_dtype == "bfloat16"
    assert baseline.vae_chunk_frames == 0 and baseline.vae_compile == "none"
    assert not baseline.fuse_vae_norm and not baseline.fast_vae_encoder
    assert not baseline.vae_norm_kernel and not baseline.dit_sum_mean_norm
    assert not baseline.dit_norm_kernel
    assert baseline.prefetch_factor == 0
    assert not baseline.cast_inputs and not baseline.cast_buffers
    assert baseline.reinit_action_head and baseline.activation_checkpointing == "full"
    legacy = args("--backend", "naive", "--checkpoint-mode", "selective", "--compile-vae-aot")
    assert legacy.attn_backend == "naive" and legacy.activation_checkpointing == "selective"
    assert legacy.vae_compile == "aot" and legacy.vae_chunk_frames == 4


def test_the_resume_fingerprint_records_the_data_order(monkeypatch):
    """A generation written before shuffling was turned on must be refused, not resumed inexactly.

    The data order is mandatory in the fingerprint, so a pre-shuffle cursor cannot silently replay.
    """
    monkeypatch.setattr(entry.dist, "get_world_size", lambda group=None: 1)
    config = entry.checkpoint_config(
        args("--out", "/tmp/x"), SimpleNamespace(sp_size=1), unique_dp=1, dataset_size=1000
    )
    assert config["data"]["order"] == "shuffled"

    pre_shuffle = json.loads(json.dumps(config))
    del pre_shuffle["data"]["order"]
    assert pre_shuffle != config, "the fingerprint has to differ, or the old cursor is accepted"


@pytest.mark.parametrize(
    "extra",
    [
        ["--grad-accum", "0"],
        ["--vae-chunk-frames", "-4"],
        ["--vae-encode-batch", "-1"],
        ["--compile-vae", "--compile-vae-aot"],
        ["--vae-compile", "jit", "--compile-vae-aot"],
        ["--adamw-mode", "fused"],
        ["--hsdp-shard-size", "2", "--zero-stage", "0"],
        ["--vae-gate-atol", "nan"],
        ["--prefetch-factor", "-1"],
        ["--fuse-vae-norm", "--vae-norm-kernel"],
        ["--dit-norm-kernel", "--dit-sum-mean-norm"],
        ["--latents", "/old-latents"],
    ],
)
def test_invalid_configurations_fail_before_loading_weights(extra):
    with pytest.raises(SystemExit):
        args(*extra)


def test_backend_and_compiler_resolution_are_independent():
    assert resolve_attention_backend("auto", "npu") == "auto"
    assert resolve_attention_backend("auto", "cuda") == "auto"
    assert resolve_attention_backend("auto", "cpu") == "naive"
    assert resolve_attention_backend("naive", "cuda") == "naive"
    assert resolve_attention_backend("fa2", "cuda") == "fa2"
    assert resolve_attention_backend("fa3", "cuda") == "fa3"
    assert resolve_attention_backend("sdpa", "cuda") == "sdpa"
    assert resolve_attention_backend("npu", "npu") == "npu"
    assert resolve_compile_backend("auto", "cuda") == "inductor"
    assert resolve_compile_backend("auto", "npu") == "npugraph_ex"
    with pytest.raises(ValueError, match="requires"):
        resolve_attention_backend("npu", "cuda")
    with pytest.raises(ValueError, match="requires"):
        resolve_attention_backend("fa2", "npu")
    with pytest.raises(ValueError, match="requires"):
        resolve_compile_backend("npugraph_ex", "cuda")


def test_accumulation_counts_all_microsteps_and_deduplicates_cp_copies():
    leader, follower = AccumulationWindow(), AccumulationWindow(count_samples=False)
    for value, meta in [(1.0, TwoWayPackedMeta([2], [3])), (7.0, TwoWayPackedMeta([4, 5], [6, 7]))]:
        for window in (leader, follower):
            window.add(meta.num_samples, meta, torch.tensor(value), {"vision": torch.tensor(value)}, wait_ms=2.0)
    assert (leader.samples, leader.ar_tokens, leader.dm_tokens) == (3, 11, 16)
    assert (follower.samples, follower.ar_tokens, follower.dm_tokens) == (0, 0, 0)
    assert leader.loss_values() == follower.loss_values() == {"total": 4.0, "vision": 5.0, "objective": 4.0}
    assert leader.wait_ms == 4.0


def test_the_understanding_key_norm_stays_frozen_like_the_reference():
    model = torch.nn.Module()
    model.time_embedder = torch.nn.Linear(2, 2)
    model.add_q_proj = torch.nn.Linear(2, 2)
    model.k_norm_und_for_gen = torch.nn.Linear(2, 2)
    model.frozen_tower = torch.nn.Linear(2, 2)

    trainable, frozen = entry.select_trainable_parameters(model)

    assert model.time_embedder.weight.requires_grad and model.add_q_proj.weight.requires_grad
    assert not model.k_norm_und_for_gen.weight.requires_grad
    assert not model.frozen_tower.weight.requires_grad
    assert trainable == 12 and frozen == 12


def test_build_optimizer_names_and_rates_both_recipe_groups():
    model = torch.nn.Module()
    model.time_embedder = torch.nn.Linear(2, 2)
    model.action_proj_in = torch.nn.Linear(2, 2)

    optimizer = entry.build_optimizer(model, choice="adamw", mode="plain", device_type="cpu")

    assert [(group["name"], group["lr"]) for group in optimizer.param_groups] == [
        ("base", entry.LR),
        ("action_heads", entry.LR * 5.0),
    ]


def test_the_recorded_learning_rates_come_from_each_parameter_group():
    optimizer = torch.optim.SGD(
        [
            {"params": [torch.nn.Parameter(torch.zeros(1))], "lr": 2e-4, "name": "base"},
            {"params": [torch.nn.Parameter(torch.zeros(1))], "lr": 1e-3, "name": "action_heads"},
        ]
    )

    assert entry.optimizer_learning_rates(optimizer) == {"lr/base": 2e-4, "lr/action_heads": 1e-3}


def test_a_package_without_metadata_is_recorded_as_missing(monkeypatch):
    assert isinstance(entry.resolve_version("pytest"), str)

    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(entry, "version", missing)
    assert entry.resolve_version("diffusers") == "absent"

    def broken(name):
        raise RuntimeError(f"no metadata for {name}")

    monkeypatch.setattr(entry, "version", broken)
    assert entry.resolve_version("diffusers").startswith("error: RuntimeError")


def action_master_payloads():
    keys = [f"model.{name}.weight#0" for name in entry.ACTION_HEAD_CHECK_NAMES] + ["model.other.weight#0"]
    tensors = [torch.tensor([float(i)]) for i in range(len(keys))]
    return {"keys": keys, "tensors": tensors}, (keys.copy(), [t.clone() for t in tensors])


def test_action_head_master_check_compares_all_modules_and_ignores_other_keys(capsys):
    live, saved = action_master_payloads()
    saved[1][-1].add_(100)
    assert entry.verify_action_head_masters(live, saved, rank=3) == sorted(entry.ACTION_HEAD_CHECK_NAMES)
    output = capsys.readouterr().out
    assert "rank 3" in output and "MATCH" in output and "sha256=" in output
    assert all(name in output for name in entry.ACTION_HEAD_CHECK_NAMES)


def test_action_head_master_check_reports_only_covered_modules():
    live, saved = action_master_payloads()
    live = {"keys": live["keys"][:1], "tensors": live["tensors"][:1]}
    saved = (saved[0][:1], saved[1][:1])
    assert entry.verify_action_head_masters(live, saved) == ["action_proj_in"]


@pytest.mark.parametrize("name", entry.ACTION_HEAD_CHECK_NAMES)
def test_action_head_master_check_rejects_each_tampered_module(name):
    live, saved = action_master_payloads()
    index = entry.ACTION_HEAD_CHECK_NAMES.index(name)
    saved[1][index].add_(1)
    with pytest.raises(RuntimeError, match=name):
        entry.verify_action_head_masters(live, saved)


def test_action_head_master_check_rejects_missing_payloads_and_keys():
    live, saved = action_master_payloads()
    for left, right in ((None, saved), (live, None)):
        with pytest.raises(RuntimeError, match="no fp32 master"):
            entry.verify_action_head_masters(left, right)
    with pytest.raises(RuntimeError, match="live keys.*saved keys"):
        entry.verify_action_head_masters({"keys": [], "tensors": []}, ([], []))
    with pytest.raises(RuntimeError, match="action_proj_in"):
        entry.verify_action_head_masters(live, (saved[0][1:], saved[1][1:]))


class ActionHead(torch.nn.Module):
    def __init__(self, width=4):
        super().__init__()
        self.input_size = width
        self.fc = torch.nn.Embedding(3, width * width)
        self.bias = torch.nn.Embedding(3, width)


class ActionModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.action_proj_in = ActionHead()
        self.action_proj_out = ActionHead()
        self.action_modality_embed = torch.nn.Parameter(torch.ones(4))
        self.frozen_tower = torch.nn.Parameter(torch.ones(2))


def export_head(model):
    return {
        "action_modality_embed": model.action_modality_embed.detach().clone(),
        **{
            f"{reference}.{name}": param.detach().clone()
            for reference, head in (("action2llm", model.action_proj_in), ("llm2action", model.action_proj_out))
            for name, param in head.named_parameters()
        },
    }


def test_action_head_initialization_and_reference_load_are_complete_and_atomic(tmp_path):
    torch.manual_seed(9)
    model = ActionModel()
    assert set(entry.reinitialize_action_head(model)) == {"action_proj_in", "action_proj_out", "action_modality_embed"}
    assert model.action_proj_in.bias.weight.count_nonzero() == 0
    assert model.action_proj_out.fc.weight.abs().max() <= 3 / 4**0.5
    assert torch.equal(model.frozen_tower, torch.ones(2))
    state = export_head(model)
    path = tmp_path / "head.pt"
    torch.save(state, path)
    other = ActionModel()
    entry.load_action_head(other, path)
    for key, value in export_head(other).items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)
    before = export_head(other)
    state["llm2action.bias.weight"] = torch.zeros(99)
    torch.save(state, path)
    with pytest.raises(ValueError, match="shape"):
        entry.load_action_head(other, path)
    for key, value in export_head(other).items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


def test_domain_slice_leaves_other_action_domains_untouched(tmp_path):
    model = ActionModel()
    before = export_head(model)
    state = {
        key: torch.full_like(value if key == "action_modality_embed" else value[1], 0.25)
        for key, value in before.items()
    }
    torch.save({"format": "action-head-domain-slice", "domain_id": 1, **state}, tmp_path / "slice.pt")
    entry.load_action_head(model, tmp_path / "slice.pt")
    for key, value in export_head(model).items():
        if key != "action_modality_embed":
            torch.testing.assert_close(value[[0, 2]], before[key][[0, 2]], rtol=0, atol=0)
            assert torch.equal(value[1], state[key])


def _run_toy_training(monkeypatch, tmp_path, *extra_args, action_masters=False, after_resume=None):
    """Run main() against a two-batch toy loader and return what it produced.

    ``extra_args`` come last, so they override the defaults above (argparse keeps the last value).
    """
    config = args(
        "--out",
        str(tmp_path),
        "--samples-per-rank",
        "1",
        "--grad-accum",
        "3",
        "--max-iter",
        "2",
        "--zero-stage",
        "0",
        "--num-workers",
        "0",
        "--metrics-every",
        "1",
        "--log-every",
        "1",
        "--save-every",
        "1",
        *extra_args,
    )
    monkeypatch.setattr(entry, "parse_args", lambda: config)
    monkeypatch.setattr(entry.colossalai, "launch_from_torch", lambda **kwargs: None)
    monkeypatch.setattr(entry.dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(entry.dist, "get_rank", lambda group=None: 0)
    accelerator = SimpleNamespace(
        name="cpu",
        communication_backend="gloo",
        get_current_device=lambda: torch.device("cpu"),
        synchronize=lambda: None,
    )
    monkeypatch.setattr(entry, "get_accelerator", lambda: accelerator)
    monkeypatch.setattr(
        entry,
        "DistCoordinator",
        lambda: SimpleNamespace(
            rank=0,
            world_size=1,
            print_on_master=lambda *a: None,
            is_master=lambda *a: True,
            block_all=lambda *a: None,
        ),
    )
    policy = SimpleNamespace(processor=SimpleNamespace(backend="naive"), packed_meta=None)
    policy.set_packed_meta = lambda meta: setattr(policy, "packed_meta", meta)
    monkeypatch.setattr(entry, "Cosmos3OmniPolicy", lambda **kwargs: policy)

    class Plugin:
        dp_group = None

        def __init__(self, **kwargs):
            assert kwargs["cast_inputs"] is False and kwargs["cast_buffers"] is False

        def prepare_dataloader(self, dataset, batch_size, distributed_sampler_cls, **kwargs):
            sampler = distributed_sampler_cls(dataset, num_replicas=1, rank=0, shuffle=False)
            return torch.utils.data.DataLoader(dataset, batch_size=batch_size, sampler=sampler)

    monkeypatch.setattr(entry, "HybridParallelPlugin", Plugin)
    # The entry defaults to the vendored reader, so the stub stands in for both names; the default
    # path would otherwise reach for the real upstream pipeline and its dependencies.
    monkeypatch.setattr(
        entry,
        "DroidActionPolicyDataset",
        lambda *a, **kw: [{"goal": 1.0, "sample_id": "a"}, {"goal": 3.0, "sample_id": "b"}],
    )
    monkeypatch.setattr(
        entry,
        "UpstreamDroidDataset",
        lambda *a, **kw: [{"goal": 1.0, "sample_id": "a"}, {"goal": 3.0, "sample_id": "b"}],
    )

    class Model(torch.nn.Module):
        config = {
            "num_hidden_layers": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "hidden_act": "relu2",
            "vocab_size": 32,
        }

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.0))
            if action_masters:
                self.action_proj_in = torch.nn.Linear(1, 1, bias=False)
                self.action_proj_out = torch.nn.Linear(1, 1, bias=False)
                self.action_modality_embed = torch.nn.Parameter(torch.ones(1))

        def enable_gradient_checkpointing(self):
            pass

        def unwrap(self):
            return self

        def forward(self):
            return SimpleNamespace(sample=[self.weight.expand(1, 1, 1, 1, 1)], action=[self.weight.expand(1, 1)])

    model, reference = Model(), Model()
    monkeypatch.setattr(entry, "build_model", lambda *a: model)
    monkeypatch.setattr(entry, "build_tokenizer", lambda *a: None)
    monkeypatch.setattr(entry, "build_vae", lambda *a, **kw: torch.nn.Linear(1, 1))

    def build_optimizer(model, *unused):
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        if action_masters:
            # Emulate the mixed-precision optimizer's master-to-working surface with CPU tensors.
            optimizer.get_master_to_working_map = lambda: {id(p): p for p in model.parameters()}
        return optimizer

    monkeypatch.setattr(entry, "build_optimizer", build_optimizer)
    if after_resume is not None:
        apply_checkpoint = entry.apply_checkpoint

        def apply_then_mutate(*a, **kw):
            result = apply_checkpoint(*a, **kw)
            after_resume(a[2], a[3])
            return result

        monkeypatch.setattr(entry, "apply_checkpoint", apply_then_mutate)

    exports = []

    class Booster:
        checkpoint_io = None

        def __init__(self, **kwargs):
            pass

        def boost(self, model, optimizer, dataloader):
            return model, optimizer, None, dataloader, None

        def backward(self, loss, optimizer):
            loss.backward()

        def save_model(self, model, path, **kwargs):
            Path(path).mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), Path(path) / "weights.pt")
            # The value at the moment of the write is the point: one of these exports has to be the
            # average, and the other has to be the weights training is actually on.
            exports.append((path, model.weight.detach().clone()))

        def save_optimizer(self, optimizer, path, **kwargs):
            Path(path).mkdir(parents=True, exist_ok=True)
            torch.save(optimizer.state_dict(), Path(path) / "state.pt")

        def load_model(self, model, path):
            model.load_state_dict(torch.load(Path(path) / "weights.pt", weights_only=True))

        def load_optimizer(self, optimizer, path):
            optimizer.load_state_dict(torch.load(Path(path) / "state.pt", weights_only=True))

    monkeypatch.setattr(entry, "Booster", Booster)

    def targets(goal):
        return {
            "vision": [torch.tensor(goal).expand(1, 1, 1, 1, 1)],
            "action": [torch.tensor(goal).expand(1, 1)],
            "vision_noisy_mask": [torch.ones(1, 1, 1, 1, 1)],
            "action_noisy_mask": [torch.ones(1, 1)],
            "raw_action_dim": 1,
        }

    def pack(batch, *a, **kw):
        policy.set_packed_meta(TwoWayPackedMeta([2], [4]))
        return {}, targets(float(batch["goal"][0]))

    monkeypatch.setattr(entry, "pack_batch", pack)
    records, summaries, manifests = [], [], []
    monkeypatch.setattr(
        entry,
        "TrainingMetrics",
        lambda **kwargs: SimpleNamespace(
            start=manifests.append, step=lambda step, **sections: records.append(sections), finish=summaries.append
        ),
    )
    monkeypatch.setattr(entry, "parallel_topology", lambda plugin, **kwargs: [])
    monkeypatch.setattr(entry, "device_memory_gib", lambda: {})
    ema_shadow = []
    real_power_ema = entry.PowerEMA

    class RecordingEMA(real_power_ema):
        """Keeps a handle on the shadow so the test can check what was written was the average."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            ema_shadow.append(self.shadow[0])

    monkeypatch.setattr(entry, "PowerEMA", RecordingEMA)
    entry.main()
    return entry, model, reference, records, summaries, manifests, targets, ema_shadow, exports


def test_sft_cycles_short_loader_and_reports_the_whole_optimizer_window(monkeypatch, tmp_path):
    entry, model, reference, records, summaries, manifests, targets, ema_shadow, exports = _run_toy_training(
        monkeypatch, tmp_path
    )
    expected_losses = []
    # The rate this optimizer is built with no longer decides anything: the entry applies the recipe's
    # schedule to every parameter group before each step, so the reference has to be taken through the
    # same schedule or it is comparing two different learning rates rather than two accumulation windows.
    reference_optim = torch.optim.SGD(reference.parameters(), lr=0.01)
    for step_index, goals in enumerate(((1.0, 3.0, 1.0), (3.0, 1.0, 3.0))):
        losses = [entry.compute_loss(reference(), targets(goal)) for goal in goals]
        loss = torch.stack(losses).mean()
        expected_losses.append(loss.item())
        loss.backward()
        entry.set_learning_rate(reference_optim, step_index)
        reference_optim.step()
        reference_optim.zero_grad()
    torch.testing.assert_close(model.weight, reference.weight)
    assert [record["loss"]["objective"] for record in records] == pytest.approx(expected_losses)
    assert [record["loss"]["total"] for record in records] == pytest.approx(expected_losses)
    assert manifests[0]["loss_metrics"] == "upstream_mean_v2"
    assert [record["data"]["samples"] for record in records] == [3, 3]
    assert [record["data"]["ar_tokens"] for record in records] == [6, 6]
    # Not the rate the optimizer was built with: the recipe's schedule scales every group before each
    # step. It scales rather than overwrites, so each group keeps its own base rate -- which is what lets
    # the action heads hold their 5x -- and this group's base is the 0.01 it was built with. Written
    # through the schedule rather than as a literal so that changing the schedule moves the expectation.
    assert [record["optim"]["lr/0"] for record in records] == pytest.approx(
        [0.01 * entry.lr_multiplier(0), 0.01 * entry.lr_multiplier(1)]
    )
    assert manifests[0]["effective_global_batch"] == 3
    assert manifests[0]["save_kind"] == "resumable_generation"
    assert manifests[0]["checkpoint_schedule"]["resumable"]["format"] == "immutable_generation"
    # The recipe's averaged weights are still exported beside the generation.  Two steps of a save-every=1
    # run leave step-1/ema and step-2/ema; check the last one is the shadow, not the live weights.
    ema_exports = [value for path, value in exports if Path(path).parent.name == "step-2" and Path(path).name == "ema"]
    assert len(ema_exports) == 1
    assert not torch.equal(ema_exports[0], model.weight.detach())
    assert torch.equal(ema_shadow[0], ema_exports[0].float())
    # Exporting the average restores the live weights afterwards.
    torch.testing.assert_close(model.weight.detach(), reference.weight)
    assert summaries[0]["steps"] == 2 and summaries[0]["completed"]

    # Both steps saved a published, checksummed generation. The toy loader holds two batches, so
    # two steps of three microsteps each end exactly on an epoch boundary.
    root = tmp_path / "checkpoints"
    latest = json.loads((root / "latest.json").read_text())
    generation = root / latest["generation"]
    assert (generation / "complete.json").is_file()
    assert len(list(root.glob("checkpoint-*"))) == 2
    state = torch.load(generation / "training_state.pt", map_location="cpu", weights_only=False)
    assert (state["step"], state["epoch"], state["sampler_cursor"]) == (2, 3, 0)
    assert (generation / "rng-00000.pt").is_file()
    manifest = json.loads((generation / "complete.json").read_text())
    assert manifest["step"] == 2 and manifest["world_size"] == 1


def test_a_stop_request_ends_the_run_after_the_current_step(monkeypatch, tmp_path):
    # The dashboard writes this file before pressing nothing else; the loop must notice it, stop after the
    # step it is in, leave a resumable generation for exactly that step and report "stopped", not "failed".
    control_dir = tmp_path / "control"
    control_dir.mkdir()
    (control_dir / "request.json").write_text(
        json.dumps({"action": "stop", "request_id": "test-stop", "requested_at": time.time(), "run_started_at": None})
    )
    _, _, _, _, summaries, _, _, _, _ = _run_toy_training(
        monkeypatch,
        tmp_path,
        "--max-iter",
        "20",
        "--save-every",
        "5",
        "--control-poll-seconds",
        "0.01",
    )
    summary = summaries[0]
    assert summary["completed"] is False
    assert summary["stopped"] is True
    terminal = json.loads((tmp_path / "metrics" / "terminal-000.json").read_text())
    assert terminal["stopped"] is True and terminal["completed"] is False
    assert terminal["last_phase"] == "stopped"
    assert 0 < terminal["step"] < 20

    # A stop that does not land on the save interval still leaves the exact step behind.
    root = tmp_path / "checkpoints"
    latest = json.loads((root / "latest.json").read_text())
    generation = root / latest["generation"]
    state = torch.load(generation / "training_state.pt", map_location="cpu", weights_only=False)
    assert state["step"] == terminal["step"]
    assert (generation / "complete.json").is_file()

    status = json.loads((control_dir / "status.json").read_text())
    assert status["phase"] == "stopped"
    assert status["stop_at_step"] == terminal["step"]


def test_an_out_of_reach_save_every_publishes_nothing(monkeypatch, tmp_path):
    """The baseline for the test below: without the flag, --save-every 50 over two steps saves nothing."""
    _run_toy_training(monkeypatch, tmp_path, "--save-every", "50")
    assert list((tmp_path / "checkpoints").glob("checkpoint-*")) == []


def test_save_every_epoch_publishes_a_generation_at_the_boundary(monkeypatch, tmp_path):
    """The toy loader is two batches and a step is three microsteps, so every step wraps the epoch.

    With --save-every out of reach -- see the test above -- a generation can only have come from the
    epoch boundary, and both steps produce one.
    """
    _run_toy_training(monkeypatch, tmp_path, "--save-every", "50", "--save-every-epoch")
    assert len(list((tmp_path / "checkpoints").glob("checkpoint-*"))) == 2


def test_a_stop_does_not_save_a_step_that_already_saved(monkeypatch, tmp_path):
    """--save-every-epoch lets a step save without being a --save-every step.

    The stop path used to ask whether the step was a --save-every step, which such a step is not, so it
    published the same step a second time. It now asks whether this step already saved.
    """
    control_dir = tmp_path / "control"
    control_dir.mkdir()
    (control_dir / "request.json").write_text(
        json.dumps(
            {
                "action": "stop",
                "request_id": "no-double-save",
                "requested_at": time.time(),
                "run_started_at": None,
            }
        )
    )
    *_, exports = _run_toy_training(
        monkeypatch,
        tmp_path,
        "--save-every",
        "50",
        "--save-every-epoch",
        "--max-iter",
        "20",
        "--control-poll-seconds",
        "0.01",
    )
    saved_steps = sorted({Path(path).parent.name for path, _ in exports})
    assert saved_steps, "the run published nothing, so this test proves nothing"
    for step_dir in saved_steps:
        assert sum(1 for path, _ in exports if Path(path).parent.name == step_dir) == 1


def test_cursor_advances_by_microstep_and_wraps_at_an_epoch_boundary():
    cursor, epoch, wrapped = entry.advance_cursor(0, 0, 2)
    assert (cursor, epoch, wrapped) == (1, 0, False)
    cursor, epoch, wrapped = entry.advance_cursor(cursor, epoch, 2)
    assert (cursor, epoch, wrapped) == (0, 1, True)
    # Three microsteps over two-batch epochs land on epoch 1, cursor 1.
    assert entry.advance_cursor(0, 1, 2) == (1, 1, False)


def test_resume_fingerprint_contains_effective_filter_prefix(monkeypatch):
    monkeypatch.setattr(entry.dist, "get_world_size", lambda group=None: 1)

    def config(*extra):
        return entry.checkpoint_config(args(*extra), SimpleNamespace(sp_size=1), unique_dp=1, dataset_size=1000)

    assert config("--filter-dict-source-prefix", "gs://ignored")["data"]["filter_dict_source_prefix"] is None
    data = config("--keep-ranges", "/ranges.json", "--filter-dict-source-prefix", "gs://dataset")["data"]
    assert data["filter_dict_source_prefix"] == "gs://dataset"
    assert data["order"] == "shuffled"


def test_checkpoint_prefix_compatibility_and_shuffle_requirement(monkeypatch, tmp_path):
    # Generate a complete checkpoint and update its digest after each simulated historical fingerprint.
    import copy
    import hashlib

    _run_toy_training(monkeypatch, tmp_path, "--save-every", "1")
    root = tmp_path / "checkpoints"
    generation = root / json.loads((root / "latest.json").read_text())["generation"]
    state_path = generation / "training_state.pt"
    manifest_path = generation / "complete.json"
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    expected = copy.deepcopy(state["config"])
    assert expected["data"]["filter_dict_source_prefix"] is None
    assert expected["data"]["order"] == "shuffled"

    def set_config(config):
        state["config"] = config
        torch.save(state, state_path)
        manifest = json.loads(manifest_path.read_text())
        manifest["files"]["training_state.pt"] = hashlib.sha256(state_path.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest))

    def validate():
        return entry.validate_checkpoint(
            generation, expected_config=expected, optional_config_paths=entry.OPTIONAL_CHECKPOINT_CONFIG_PATHS
        )

    old = copy.deepcopy(expected)
    del old["data"]["filter_dict_source_prefix"]
    set_config(old)
    validate()
    resumed = _run_toy_training(monkeypatch, tmp_path, "--max-iter", "3", "--resume", str(generation))
    assert resumed[4][0]["completed"] is True and resumed[4][0]["steps"] == 3

    changed = copy.deepcopy(expected)
    changed["data"]["filter_dict_source_prefix"] = "gs://different"
    set_config(changed)
    with pytest.raises(ValueError, match="filter_dict_source_prefix"):
        validate()

    old_unshuffled = copy.deepcopy(old)
    del old_unshuffled["data"]["order"]
    set_config(old_unshuffled)
    with pytest.raises(ValueError, match="order"):
        validate()


def test_cp_rank_flops_aggregate_without_duplicate_samples():
    from examples.worldmodel.cosmos3_harness.training_metrics import aggregate_records, cosmos3_step_flops, make_record

    model = entry.Cosmos3FlopsModel(2, 64, 128, 4, 2, 16, 2, 100)
    windows = [AccumulationWindow(), AccumulationWindow(count_samples=False)]
    for window in windows:
        window.add(2, TwoWayPackedMeta([2, 4], [3, 5]), torch.tensor(1.0), {})
    full = cosmos3_step_flops(model, samples=2, ar_tokens=6, dm_tokens=8, checkpointing="full", include_vae=True)
    timings = {"forward": 20.0, "backward": 30.0, "vae": 10.0}
    fields = [
        entry.rank_flops_fields(
            model,
            w,
            sp_size=2,
            cp_leader=(rank == 0),
            step_ms=100.0,
            timings=timings,
            checkpointing="full",
            peak_tflops=100.0,
        )
        for rank, w in enumerate(windows)
    ]
    for field in ("flops_forward", "flops_backward"):
        assert fields[0][field] == pytest.approx(full[field] / 2)
        assert fields[1][field] == pytest.approx(full[field] / 2)
    assert fields[0]["flops_vae"] == full["flops_vae"] > 0
    assert fields[1]["flops_vae"] == 0
    assert fields[1]["mfu_vae"] is None
    assert fields[0]["mfu"] == pytest.approx(fields[0]["flops"] / 0.1 / 1e14)
    assert fields[1]["mfu"] == pytest.approx(fields[1]["flops"] / 0.1 / 1e14)

    records = [
        make_record(
            1,
            rank=rank,
            data={"samples": w.samples, "ar_tokens": w.ar_tokens, "dm_tokens": w.dm_tokens},
            perf={**fields[rank], "step_ms": 100.0, "forward_ms": 20.0, "backward_ms": 30.0},
        )
        for rank, w in enumerate(windows)
    ]
    aggregate = aggregate_records(records)
    assert aggregate["data"] == {"samples": 2, "ar_tokens": 6, "dm_tokens": 8}
    for field in ("flops", "flops_forward", "flops_backward", "flops_vae"):
        assert aggregate["perf"][field] == pytest.approx(full[field])
    assert aggregate["perf"]["mfu"] == pytest.approx(full["flops"] / 0.1 / (2 * 1e14))
    assert aggregate["perf"]["mfu_forward"] == pytest.approx(full["flops_forward"] / 0.02 / (2 * 1e14))
    assert aggregate["perf"]["mfu_vae"] == pytest.approx(full["flops_vae"] / 0.01 / (2 * 1e14))


@pytest.mark.parametrize("timestamped", [False, True], ids=["legacy", "timestamped"])
def test_resume_does_not_replay_a_previous_stop(monkeypatch, tmp_path, timestamped):
    # Publish a stop after the first control receives its actual manifest timestamp. Leave that request
    # in place across the second run, which must finish instead of consuming it again.
    original_control = entry.RunControl

    class StopFirstRun(original_control):
        def start(self):
            self.directory.mkdir(parents=True, exist_ok=True)
            self.request_path.write_text(
                json.dumps(
                    {
                        "action": "stop",
                        "request_id": "first-attempt",
                        "requested_at": time.time(),
                        "run_started_at": self.run_started_at if timestamped else None,
                    }
                )
            )
            super().start()
            self._poll()
            return self

    class PollOnStart(original_control):
        def start(self):
            super().start()
            self._poll()
            return self

    monkeypatch.setattr(entry, "RunControl", StopFirstRun)
    common = ("--max-iter", "20", "--save-every", "50", "--control-poll-seconds", "0.01")
    first = _run_toy_training(monkeypatch, tmp_path, *common)
    assert first[4][0]["stopped"] is True
    first_step = first[4][0]["steps"]
    assert 0 < first_step < 20
    request_path = tmp_path / "control" / "request.json"
    request = request_path.read_text()

    monkeypatch.setattr(entry, "RunControl", PollOnStart)
    resumed = _run_toy_training(monkeypatch, tmp_path, *common, "--resume", str(tmp_path / "checkpoints"))
    assert request_path.read_text() == request
    assert resumed[4][0]["completed"] is True
    assert resumed[4][0]["stopped"] is False
    assert resumed[4][0]["steps"] == 20
    assert len(resumed[3]) == 20 - first_step


@pytest.mark.parametrize("corrupt", [None, *entry.ACTION_HEAD_CHECK_NAMES])
def test_main_resume_checks_restored_action_masters_before_training(monkeypatch, tmp_path, capsys, corrupt):
    # Exercise a published generation and the real checkpoint loader. A post-load corruption simulates
    # a faulty restoration without changing the on-disk generation or its integrity digest.
    monkeypatch.delenv("COSMOS3_CHECK_ACTION_HEAD", raising=False)
    _run_toy_training(monkeypatch, tmp_path, "--max-iter", "1", action_masters=True)
    monkeypatch.setenv("COSMOS3_CHECK_ACTION_HEAD", "1")
    calls = []

    def after_resume(model, optimizer):
        calls.append("loaded")
        original_train = model.train

        def record_train(*a, **kw):
            calls.append("train")
            return original_train(*a, **kw)

        model.train = record_train
        if corrupt:
            parameter = dict(model.named_parameters())[
                corrupt if corrupt == "action_modality_embed" else f"{corrupt}.weight"
            ]
            with torch.no_grad():
                parameter.add_(1)

    if corrupt:
        with pytest.raises(RuntimeError, match=corrupt):
            _run_toy_training(
                monkeypatch,
                tmp_path,
                "--max-iter",
                "2",
                "--resume",
                str(tmp_path / "checkpoints"),
                action_masters=True,
                after_resume=after_resume,
            )
        # A new generation would mean the resumed loop reached an optimizer step.
        assert len(list((tmp_path / "checkpoints").glob("checkpoint-*"))) == 1
        assert "MISMATCH" in capsys.readouterr().out
    else:
        resumed = _run_toy_training(
            monkeypatch,
            tmp_path,
            "--max-iter",
            "2",
            "--resume",
            str(tmp_path / "checkpoints"),
            action_masters=True,
            after_resume=after_resume,
        )
        output = capsys.readouterr().out
        assert "MATCH" in output
        assert all(name in output for name in entry.ACTION_HEAD_CHECK_NAMES)
        assert resumed[4][0]["completed"] and resumed[4][0]["steps"] == 2
        assert len(resumed[3]) == 1
    assert calls == (["loaded"] if corrupt else ["loaded", "train"])


def test_action_master_check_handles_noncontiguous_views_and_rejects_shape_mismatch(capsys):
    live, saved = action_master_payloads()
    view = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
    assert not view.is_contiguous()
    live["tensors"][0] = view
    saved[1][0] = view.clone(memory_format=torch.contiguous_format)
    assert entry.verify_action_head_masters(live, saved) == sorted(entry.ACTION_HEAD_CHECK_NAMES)
    assert "MATCH" in capsys.readouterr().out
    # Same flattened bytes but a different shape must not compare equal.
    saved[1][0] = view.contiguous().reshape(-1)
    with pytest.raises(RuntimeError, match=entry.ACTION_HEAD_CHECK_NAMES[0]):
        entry.verify_action_head_masters(live, saved)


def test_filter_prefix_environment_and_explicit_overrides(monkeypatch):
    monkeypatch.setenv(entry.DROID_FILTER_SOURCE_PREFIX, "gs://from-env")
    assert args().filter_dict_source_prefix == "gs://from-env"
    assert args("--filter-dict-source-prefix", "gs://explicit").filter_dict_source_prefix == "gs://explicit"
    assert args("--filter-dict-source-prefix", "").filter_dict_source_prefix == ""
    monkeypatch.delenv(entry.DROID_FILTER_SOURCE_PREFIX)
    assert args().filter_dict_source_prefix == ""


def test_flops_conservation_across_dp_groups_and_fresh_windows():
    from examples.worldmodel.cosmos3_harness.training_metrics import aggregate_records, cosmos3_step_flops, make_record

    model = entry.Cosmos3FlopsModel(2, 64, 128, 4, 2, 16, 2, 100)
    timings = {"forward": 20.0, "backward": 30.0, "vae": 10.0}
    records, expected_totals = [], dict.fromkeys(("flops", "flops_forward", "flops_backward", "flops_vae"), 0.0)
    # Two DP groups with distinct loads, each replicated across four CP ranks.
    for dp, lengths in enumerate(([2, 4], [1, 3, 5])):
        dm_lengths = [n + 1 for n in lengths]
        expected = cosmos3_step_flops(
            model,
            samples=len(lengths),
            ar_tokens=sum(lengths),
            dm_tokens=sum(dm_lengths),
            checkpointing="full",
            include_vae=True,
        )
        for name in expected_totals:
            expected_totals[name] += expected[name]
        for cp in range(4):
            window = AccumulationWindow(count_samples=cp == 0)
            window.add(len(lengths), TwoWayPackedMeta(lengths, dm_lengths), torch.tensor(1.0), {})
            fields = entry.rank_flops_fields(
                model,
                window,
                sp_size=4,
                cp_leader=cp == 0,
                step_ms=100.0,
                timings=timings,
                checkpointing="full",
                peak_tflops=100.0,
            )
            assert fields["flops_vae"] == (expected["flops_vae"] if cp == 0 else 0)
            assert fields["flops_forward"] == pytest.approx(expected["flops_forward"] / 4)
            assert fields["flops_backward"] == pytest.approx(expected["flops_backward"] / 4)
            assert fields["tflops"] == pytest.approx(fields["flops"] / 0.1 / 1e12)
            records.append(
                make_record(
                    1,
                    rank=dp * 4 + cp,
                    data={"samples": window.samples, "ar_tokens": window.ar_tokens, "dm_tokens": window.dm_tokens},
                    perf={**fields, "step_ms": 100.0, "forward_ms": 20.0, "backward_ms": 30.0},
                )
            )
            # AccumulationWindow has no reset method: main creates a new one for each optimizer update.
            fresh = AccumulationWindow(count_samples=cp == 0)
            fresh.add(1, TwoWayPackedMeta([1], [2]), torch.tensor(1.0), {})
            assert (fresh.group_samples, fresh.group_ar_tokens, fresh.group_dm_tokens) == (1, 1, 2)
            assert fresh.samples == (1 if cp == 0 else 0)
    aggregate = aggregate_records(records)
    assert aggregate["data"] == {"samples": 5, "ar_tokens": 15, "dm_tokens": 20}
    for name, total in expected_totals.items():
        assert aggregate["perf"][name] == pytest.approx(total)
    assert aggregate["perf"]["tflops"] == pytest.approx(expected_totals["flops"] / 0.1 / 1e12)
    assert aggregate["perf"]["tflops"] == pytest.approx(sum(record["perf"]["tflops"] for record in records))
