"""Loading Hugging Face checkpoints, and checkpoints of other plugins or versions, with the parallel plugins."""

import os

import pytest
import torch
import torch.distributed as dist
import transformers
from peft import LoraConfig
from torch.optim import Adam
from utils import shared_tempdir

import colossalai
from colossalai._compat import is_transformers_v5
from colossalai.booster import Booster
from colossalai.booster.plugin import HybridParallelPlugin, LowLevelZeroPlugin, MoeHybridParallelPlugin, TorchDDPPlugin
from colossalai.checkpoint_io.utils import (
    get_optimizer_base_filenames,
    load_optimizer_state,
    load_param_groups,
    save_param_groups,
    save_state_dict,
)
from colossalai.lazy import LazyInitContext
from colossalai.testing import clear_cache_before_run, parameterize, rerun_if_address_is_in_use, spawn

TEXT = dict(
    # The vocabulary is padded to a multiple of 64 per tensor parallel rank, so every rank holds real tokens.
    vocab_size=128,
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=4,
    max_position_embeddings=32,
)


def _model_and_config(name):
    if name == "mixtral":
        return transformers.MixtralForCausalLM, transformers.MixtralConfig(
            **TEXT, num_local_experts=4, num_experts_per_tok=2
        )
    if name == "qwen3_moe":
        return transformers.Qwen3MoeForCausalLM, transformers.Qwen3MoeConfig(
            **TEXT, head_dim=8, moe_intermediate_size=16, num_experts=4, num_experts_per_tok=2
        )
    if name == "vit":
        return transformers.ViTForImageClassification, transformers.ViTConfig(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            image_size=8,
            patch_size=4,
            num_labels=4,
        )
    if name == "llama":
        return transformers.LlamaForCausalLM, transformers.LlamaConfig(**TEXT)
    if name == "qwen3_tied":
        return transformers.Qwen3ForCausalLM, transformers.Qwen3Config(**TEXT, head_dim=8, tie_word_embeddings=True)
    raise ValueError(name)


def _plugin(mode):
    common = dict(precision="fp32", initial_scale=1)
    if mode == "tp":
        return HybridParallelPlugin(tp_size=2, pp_size=1, **common)
    if mode == "pp":
        return HybridParallelPlugin(tp_size=1, pp_size=2, num_microbatches=2, **common)
    if mode == "dp":
        return HybridParallelPlugin(tp_size=1, pp_size=1, **common)
    if mode == "ep":
        return MoeHybridParallelPlugin(tp_size=1, pp_size=1, ep_size=2, zero_stage=1, precision="bf16")
    raise ValueError(mode)


def _save_published(name, path, shard):
    """Write the layout that is found on the Hugging Face Hub."""
    cls, config = _model_and_config(name)
    if dist.get_rank() == 0:
        torch.manual_seed(0)
        cls(config).save_pretrained(path, max_shard_size="20KB" if shard else "1GB")
        assert os.path.exists(os.path.join(path, "model.safetensors.index.json")) == shard
    dist.barrier()


def _assert_same_local_parameters(model, reference):
    expected = dict(reference.unwrap().named_parameters(remove_duplicate=False))
    actual = dict(model.unwrap().named_parameters(remove_duplicate=False))
    assert actual.keys() == expected.keys() and len(actual) > 0
    for name, param in actual.items():
        assert torch.equal(param, expected[name]), name


@clear_cache_before_run()
@parameterize("shard", [False, True])
@parameterize("lazy", [False, True])
@parameterize(
    "case",
    [
        ("mixtral", "dp"),
        ("mixtral", "tp"),
        ("mixtral", "ep"),
        ("qwen3_moe", "dp"),
        ("qwen3_moe", "ep"),
        ("vit", "tp"),
        ("vit", "pp"),
        ("llama", "tp"),
        ("qwen3_tied", "tp"),
        ("qwen3_tied", "pp"),
    ],
)
def check_load_published_checkpoint(case, lazy, shard):
    name, mode = case
    cls, config = _model_and_config(name)
    with shared_tempdir() as path:
        _save_published(name, path, shard)
        # Transformers converts the weights here, before anything is parallelized.
        reference, *_ = Booster(plugin=_plugin(mode)).boost(cls.from_pretrained(path, dtype=torch.float32))

        torch.manual_seed(1)
        booster = Booster(plugin=_plugin(mode))
        if lazy:
            with LazyInitContext():
                model = cls.from_pretrained(path)
            model, *_ = booster.boost(model)
        else:
            model, *_ = booster.boost(cls(config))
            booster.load_model(model, path)

        _assert_same_local_parameters(model, reference)


@clear_cache_before_run()
@parameterize("shard", [False, True])
def check_load_published_checkpoint_with_lora(shard):
    cls, config = _model_and_config("mixtral")
    with shared_tempdir() as path:
        _save_published("mixtral", path, shard)
        models = []
        for seed, load in ((None, False), (1, True)):
            booster = Booster(plugin=_plugin("dp"))
            if load:
                torch.manual_seed(seed)
                model = cls(config)
            else:
                model = cls.from_pretrained(path, dtype=torch.float32)
            model = booster.enable_lora(model, lora_config=LoraConfig(target_modules=["q_proj", "v_proj"], r=2))
            model, *_ = booster.boost(model)
            if load:
                booster.load_model(model, path)
            models.append({k: v for k, v in model.unwrap().state_dict().items() if "lora_" not in k})
        assert models[0].keys() == models[1].keys()
        for key in models[0]:
            assert torch.equal(models[0][key], models[1][key]), key


@clear_cache_before_run()
@parameterize("shard", [False, True])
def check_missing_weights_are_not_silent(shard):
    cls, config = _model_and_config("llama")
    with shared_tempdir() as path:
        if dist.get_rank() == 0:
            # The base model has no head.
            cls(config).model.save_pretrained(path, max_shard_size="20KB" if shard else "1GB")
        dist.barrier()
        booster = Booster(plugin=_plugin("tp"))
        model, *_ = booster.boost(cls(config))
        with pytest.raises(RuntimeError, match="lm_head.weight"):
            booster.load_model(model, path)
        head = model.unwrap().lm_head.weight.detach().clone()
        booster.load_model(model, path, strict=False)
        assert torch.equal(model.unwrap().lm_head.weight, head)


def _train(booster, model, optimizer, steps):
    for step in range(steps):
        generator = torch.Generator().manual_seed(step)
        input_ids = torch.randint(0, TEXT["vocab_size"], (2, 8), generator=generator).cuda()
        batch = dict(input_ids=input_ids, labels=input_ids)
        if isinstance(booster.plugin, HybridParallelPlugin) and booster.plugin.pp_size > 1:
            booster.execute_pipeline(iter([batch]), model, lambda outputs, inputs: outputs.loss, optimizer)
        else:
            booster.backward(model(**batch).loss, optimizer)
        optimizer.step()
        optimizer.zero_grad()


@clear_cache_before_run()
@parameterize("shard", [False, True])
@parameterize("mode", ["tp", "pp", "zero"])
def check_resume_from_older_torch(mode, shard):
    """Options that torch added to Adam after the checkpoint was written must not disappear."""
    cls, config = _model_and_config("llama")

    def build():
        if mode == "zero":
            plugin = HybridParallelPlugin(tp_size=1, pp_size=1, zero_stage=2, precision="bf16")
        else:
            plugin = _plugin(mode)
        booster = Booster(plugin=plugin)
        torch.manual_seed(0)
        model = cls(config)
        model, optimizer, *_ = booster.boost(model, Adam(model.parameters(), lr=1e-3))
        return booster, model, optimizer

    booster, model, optimizer = build()
    _train(booster, model, optimizer, steps=1)
    with shared_tempdir() as path:
        booster.save_model(model, f"{path}/model", shard=shard)
        booster.save_optimizer(optimizer, f"{path}/optimizer", shard=shard)
        dist.barrier()
        if dist.get_rank() == 0:
            if shard:
                file = os.path.join(path, "optimizer", get_optimizer_base_filenames()[2])
                content = {"param_groups": load_param_groups(file)}
            else:
                file = f"{path}/optimizer"
                content = load_optimizer_state(file)
            for group in content["param_groups"]:
                # torch 2.5 does not write this option.
                assert group.pop("decoupled_weight_decay") is False
                group["lr"] = 5e-4
            if shard:
                save_param_groups(content, file)
            else:
                save_state_dict(content, file, use_safetensors=False)
        dist.barrier()

        new_booster, new_model, new_optimizer = build()
        new_booster.load_model(new_model, f"{path}/model")
        new_booster.load_optimizer(new_optimizer, f"{path}/optimizer")

    for group in optimizer.param_groups:
        group["lr"] = 5e-4
    assert all(group["lr"] == 5e-4 for group in new_optimizer.param_groups)
    _train(booster, model, optimizer, steps=2)
    _train(new_booster, new_model, new_optimizer, steps=2)
    _assert_same_local_parameters(new_model, model)


@clear_cache_before_run()
@parameterize("shard", [False, True])
def check_zero_to_ddp_to_zero(shard):
    """The weights trained by DDP must survive when the run returns to ZeRO."""
    cls, config = _model_and_config("llama")

    def build(plugin):
        booster = Booster(plugin=plugin)
        torch.manual_seed(0)
        model = cls(config)
        model, optimizer, *_ = booster.boost(model, Adam(model.parameters(), lr=1e-2))
        return booster, model, optimizer

    def move(source, target, path):
        source[0].save_model(source[1], f"{path}/model", shard=shard)
        source[0].save_optimizer(source[2], f"{path}/optimizer", shard=shard)
        dist.barrier()
        target[0].load_model(target[1], f"{path}/model")
        target[0].load_optimizer(target[2], f"{path}/optimizer")

    zero = build(LowLevelZeroPlugin(stage=1, precision="bf16"))
    _train(*zero, steps=2)
    ddp = build(TorchDDPPlugin())
    with shared_tempdir() as path:
        move(zero, ddp, path)
    _train(*ddp, steps=20)
    resumed = build(LowLevelZeroPlugin(stage=1, precision="bf16"))
    with shared_tempdir() as path:
        move(ddp, resumed, path)

    # A step without an update copies the master weights back into the model.
    for group in resumed[2].param_groups:
        group["lr"] = 0.0
    _train(*resumed, steps=1)
    trained = dict(ddp[1].unwrap().named_parameters())
    for name, param in resumed[1].unwrap().named_parameters():
        torch.testing.assert_close(param, trained[name].to(param.dtype), msg=lambda m: f"{name}: {m}")


def _run_published(rank, world_size, port):
    colossalai.launch(rank=rank, world_size=world_size, host="localhost", port=port, backend="nccl")
    check_load_published_checkpoint()
    check_load_published_checkpoint_with_lora()
    check_missing_weights_are_not_silent()


def _run_resume(rank, world_size, port):
    colossalai.launch(rank=rank, world_size=world_size, host="localhost", port=port, backend="nccl")
    check_resume_from_older_torch()
    check_zero_to_ddp_to_zero()


@pytest.mark.dist
@pytest.mark.skipif(not is_transformers_v5(), reason="The published layouts only differ in Transformers v5")
@rerun_if_address_is_in_use()
def test_load_published_checkpoint():
    spawn(_run_published, 2)


@pytest.mark.dist
@rerun_if_address_is_in_use()
def test_resume_optimizer_from_other_setups():
    spawn(_run_resume, 2)
