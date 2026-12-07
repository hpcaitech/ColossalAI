"""CPU contracts for shared combine-mode wiring, without accelerator initialization.

Complete production definitions execute with dispatcher/collective doubles. These
tests cover selection, validation and Parameter identity, not native NPU kernels.
"""

import ast
import math
import sys
import warnings
from dataclasses import replace
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]


def _definitions(relative, names, namespace):
    source = REPO / relative
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    assert {node.name for node in nodes} == set(names), f"missing production definitions in {relative}"
    module = ast.Module(body=[*ast.parse("from __future__ import annotations").body, *nodes], type_ignores=[])
    exec(compile(module, str(source), "exec"), namespace)
    return namespace


class _GradScale(Enum):
    IN_FORWARD = "in_forward"
    IN_REDUCTION = "in_reduction"


class _Dispatcher:
    def __init__(self, num_experts, ep_group=None, *, combine_mode="fp32"):
        self.num_experts, self.ep_group, self.combine_mode = num_experts, ep_group, combine_mode


def _layer(monkeypatch, ep_size=1, ep_rank=0):
    for name, implementation in (("npu_dispatcher", _Dispatcher), ("npu_experts", object)):
        module = ModuleType(f"colossalai.moe.{name}")
        setattr(module, "NPUAllToAllDispatcher" if name == "npu_dispatcher" else "NPUExperts", implementation)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    namespace = dict(
        __package__="colossalai.moe",
        math=math,
        replace=replace,
        torch=torch,
        nn=nn,
        F=F,
        dist=SimpleNamespace(
            is_initialized=lambda: ep_size > 1,
            get_world_size=lambda group: ep_size,
            get_rank=lambda group: ep_rank,
            group=SimpleNamespace(WORLD=object()),
        ),
        ExpertGradScale=_GradScale,
        NCCLAllToAllDispatcher=_Dispatcher,
        GroupedMMExperts=object,
        set_moe_tensor_ep_group=lambda parameter, group: setattr(parameter, "ep_group", group),
        set_moe_tensor_ep_fused=lambda parameter: setattr(parameter, "ep_fused", True),
        set_expert_grad_scale=lambda parameter, scale: setattr(parameter, "grad_scale", scale),
    )
    namespace["validate_combine_mode"] = _definitions("colossalai/moe/_combine.py", ["validate_combine_mode"], {})[
        "validate_combine_mode"
    ]
    return _definitions("colossalai/moe/layer.py", ["EPMoELayer"], namespace)["EPMoELayer"]


@pytest.mark.parametrize("backend", ["torch", "npu"])
@pytest.mark.parametrize("combine_mode", ["fp32", "hf_eager"])
def test_default_dispatcher_receives_shared_combine_mode(monkeypatch, backend, combine_mode):
    layer = _layer(monkeypatch)(2, 4, 3, backend=backend, combine_mode=combine_mode)
    assert layer.dispatcher.combine_mode == combine_mode
    assert layer.combine_mode == combine_mode
    assert layer.gate_up_proj.shape == (2, 6, 4)


@pytest.mark.parametrize("backend", ["torch", "npu"])
def test_omitted_mode_retains_fp32_default(monkeypatch, backend):
    layer = _layer(monkeypatch)(2, 4, 3, backend=backend)
    assert layer.dispatcher.combine_mode == layer.combine_mode == "fp32"


@pytest.mark.parametrize("backend", ["torch", "npu"])
def test_legacy_custom_dispatcher_keeps_default_protocol(monkeypatch, backend):
    dispatcher = object()  # Existing custom dispatchers do not need a mode attribute.
    layer = _layer(monkeypatch)(2, 4, 3, dispatcher=dispatcher, backend=backend)
    assert layer.dispatcher is dispatcher


def test_explicit_dispatcher_takes_precedence_over_default_mode(monkeypatch):
    dispatcher = _Dispatcher(2, combine_mode="hf_eager")
    layer = _layer(monkeypatch)(2, 4, 3, dispatcher=dispatcher)
    assert layer.dispatcher is dispatcher
    assert layer.combine_mode == "hf_eager"


@pytest.mark.parametrize("dispatcher", [object(), _Dispatcher(2)])
def test_explicit_hf_eager_requires_matching_custom_dispatcher(monkeypatch, dispatcher):
    with pytest.raises(ValueError, match="combine_mode|hf_eager"):
        _layer(monkeypatch)(2, 4, 3, dispatcher=dispatcher, combine_mode="hf_eager")


def test_explicit_matching_custom_dispatcher_is_preserved(monkeypatch):
    dispatcher = _Dispatcher(2, combine_mode="hf_eager")
    layer = _layer(monkeypatch)(2, 4, 3, dispatcher=dispatcher, combine_mode="hf_eager")
    assert layer.dispatcher is dispatcher


@pytest.mark.parametrize("mode", ["eager", None])
def test_invalid_combine_mode_fails_before_parameter_allocation(monkeypatch, mode):
    layer_class = _layer(monkeypatch)
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: pytest.fail("allocated before validating mode"))
    with pytest.raises(ValueError, match="combine_mode|combine mode"):
        layer_class(2, 4, 3, combine_mode=mode)


def _adapter(monkeypatch, ep_size=1, ep_rank=0):
    layer_class = _layer(monkeypatch, ep_size=ep_size, ep_rank=ep_rank)
    materialized = []
    namespace = dict(
        torch=torch,
        warnings=warnings,
        LazyInitContext=SimpleNamespace(materialize=lambda module: materialized.append(module)),
        EPMoELayer=layer_class,
        GroupedMMExperts=object,
        ReferenceExperts=object,
        set_moe_tensor_ep_group=lambda parameter, group: setattr(parameter, "ep_group", group),
        set_moe_tensor_ep_fused=lambda parameter: setattr(parameter, "ep_fused", True),
        set_expert_grad_scale=lambda parameter, scale: setattr(parameter, "grad_scale", scale),
    )
    namespace["validate_combine_mode"] = _definitions("colossalai/moe/_combine.py", ["validate_combine_mode"], {})[
        "validate_combine_mode"
    ]
    cls = _definitions(
        "colossalai/shardformer/modeling/_qwen3_moe_tf5.py",
        ["_shard_param_in_place", "Qwen3MoeEPExperts"],
        namespace,
    )["Qwen3MoeEPExperts"]
    return cls, materialized


def _native_module():
    module = nn.Module()
    module.num_experts, module.hidden_dim, module.intermediate_dim = 2, 4, 3
    module.act_fn = F.silu
    module.gate_up_proj = nn.Parameter(torch.arange(48, dtype=torch.float32).reshape(2, 6, 4))
    module.down_proj = nn.Parameter(torch.arange(24, dtype=torch.float32).reshape(2, 4, 3))
    return module


@pytest.mark.parametrize("backend", ["torch", "npu"])
@pytest.mark.parametrize("ep_size,ep_rank", [(1, 0), (2, 1)])
def test_adapter_forwards_mode_and_preserves_optimizer_parameters(monkeypatch, backend, ep_size, ep_rank):
    adapter, materialized = _adapter(monkeypatch, ep_size=ep_size, ep_rank=ep_rank)
    native = _native_module()
    optimizer = torch.optim.SGD(native.parameters(), lr=0.1)
    original = dict(native.named_parameters())
    values = {name: parameter.detach().clone() for name, parameter in original.items()}
    layer = adapter.from_native_module(native, ep_group=object(), backend=backend, combine_mode="hf_eager")
    assert materialized == [native]
    assert layer.dispatcher.combine_mode == "hf_eager"
    assert layer.num_local_experts == 2 // ep_size
    for name, parameter in layer.named_parameters():
        assert parameter is original[name]
        assert any(parameter is item for item in optimizer.param_groups[0]["params"])
        local_start = ep_rank * layer.num_local_experts
        expected = values[name][local_start : local_start + layer.num_local_experts]
        torch.testing.assert_close(parameter, expected, atol=0, rtol=0)


def test_adapter_rejects_invalid_mode_before_materialization(monkeypatch):
    adapter, materialized = _adapter(monkeypatch)
    native = _native_module()
    original = dict(native.named_parameters())
    with pytest.raises(ValueError, match="combine_mode|combine mode"):
        adapter.from_native_module(native, ep_group=object(), combine_mode="unknown")
    assert materialized == []
    assert all(parameter is dict(native.named_parameters())[name] for name, parameter in original.items())


def _policy_definitions():
    class PolicyDouble:
        def append_or_create_submodule_replacement(self, description, policy, target_key):
            entry = policy.setdefault(target_key, SimpleNamespace(sub_module_replacement=[]))
            entry.sub_module_replacement.extend(description if isinstance(description, list) else [description])

    namespace = dict(
        Policy=PolicyDouble,
        nn=nn,
        warnings=warnings,
        Qwen3MoeDecoderLayer=type("Decoder", (), {}),
        Qwen3MoeModel=type("Model", (), {}),
        Qwen3MoeEPExperts=object,
        SubModuleReplacementDescription=SimpleNamespace,
    )
    namespace["validate_combine_mode"] = _definitions("colossalai/moe/_combine.py", ["validate_combine_mode"], {})[
        "validate_combine_mode"
    ]
    return _definitions(
        "colossalai/shardformer/policies/_qwen3_moe_tf5.py",
        ["_resolve_moe_combine_mode", "Qwen3MoePolicy"],
        namespace,
    )


@pytest.mark.parametrize("implementation,expected", [(None, "hf_eager"), ("eager", "hf_eager"), ("grouped_mm", "fp32")])
def test_policy_uses_actual_hf_public_implementation(implementation, expected):
    definitions = _policy_definitions()

    class Config:
        # The HF 5.17 decorator reads this getter, not the backing internal field.
        _experts_implementation_internal = "deliberately_not_the_effective_value"

        @property
        def _experts_implementation(self):
            return implementation

    assert definitions["_resolve_moe_combine_mode"](Config(), {}) == expected


@pytest.mark.parametrize("implementation", ["custom_kernel", {"text_config": "eager"}])
def test_policy_requires_explicit_mode_for_unknown_implementation(implementation):
    resolver = _policy_definitions()["_resolve_moe_combine_mode"]
    with pytest.raises(ValueError, match="moe_combine_mode"):
        resolver(SimpleNamespace(_experts_implementation=implementation), {})


@pytest.mark.parametrize("mode", ["fp32", "hf_eager"])
def test_policy_explicit_override_does_not_guess_unknown_hf_implementation(mode):
    resolver = _policy_definitions()["_resolve_moe_combine_mode"]
    assert resolver(SimpleNamespace(_experts_implementation="custom_kernel"), {"moe_combine_mode": mode}) == mode


def test_policy_rejects_invalid_explicit_override():
    resolver = _policy_definitions()["_resolve_moe_combine_mode"]
    with pytest.raises(ValueError, match="combine_mode|combine mode"):
        resolver(SimpleNamespace(_experts_implementation="eager"), {"moe_combine_mode": "eager"})


@pytest.mark.parametrize("backend", ["torch", "npu"])
@pytest.mark.parametrize("override,expected", [(None, "hf_eager"), ("fp32", "fp32")])
@pytest.mark.parametrize("implementation", [None, "eager"])
def test_policy_passes_effective_combine_mode_to_shared_adapter(backend, override, expected, implementation):
    definitions = _policy_definitions()
    policy = object.__new__(definitions["Qwen3MoePolicy"])
    extra_kwargs = {"moe_backend": backend}
    if override is not None:
        extra_kwargs["moe_combine_mode"] = override
    group = object()
    policy.shard_config = SimpleNamespace(
        extra_kwargs=extra_kwargs,
        ep_group=group,
        enable_sequence_parallelism=False,
        enable_tensor_parallelism=False,
        enable_fused_normalization=False,
        enable_flash_attention=False,
    )
    policy.pipeline_stage_manager, policy.tie_weight = None, False
    policy.model = SimpleNamespace(config=SimpleNamespace(_experts_implementation=implementation))
    result = policy.module_policy()
    replacement = result[definitions["Qwen3MoeDecoderLayer"]].sub_module_replacement[0]
    assert replacement.suffix == "mlp.experts"
    assert replacement.target_module is definitions["Qwen3MoeEPExperts"]
    assert replacement.kwargs == {"ep_group": group, "backend": backend, "combine_mode": expected}


def test_policy_does_not_infer_unused_mode_when_experts_are_not_replaced():
    definitions = _policy_definitions()
    policy = object.__new__(definitions["Qwen3MoePolicy"])
    policy.shard_config = SimpleNamespace(
        extra_kwargs={},
        ep_group=None,
        enable_sequence_parallelism=False,
        enable_tensor_parallelism=False,
        enable_fused_normalization=False,
        enable_flash_attention=False,
    )
    policy.pipeline_stage_manager, policy.tie_weight = None, False
    policy.model = SimpleNamespace(config=SimpleNamespace(_experts_implementation=None))
    assert policy.module_policy() == {}
