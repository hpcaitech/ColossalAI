"""Execute the real constructor's option handling, before distributed setup.

Only that source prefix is loaded: these tests are not plugin/runtime acceptance.
They remain usable on CPU/Windows without importing accelerator dependencies.
"""

import ast
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest


def _constructor_options(**kwargs):
    path = Path(__file__).resolve().parents[2] / "colossalai/booster/plugin/moe_hybrid_parallel_plugin.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MoeHybridParallelPlugin")
    constructor = copy.deepcopy(
        next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    )
    boundary = next(i for i, node in enumerate(constructor.body) if isinstance(node, ast.Assert))
    constructor.body = constructor.body[:boundary] + [
        ast.Return(
            value=ast.Tuple(
                elts=[ast.Name(id="zero_stage", ctx=ast.Load()), ast.Name(id="overlap_communication", ctx=ast.Load())],
                ctx=ast.Load(),
            )
        )
    ]
    constructor.returns = None
    for arg in (*constructor.args.posonlyargs, *constructor.args.args, *constructor.args.kwonlyargs):
        arg.annotation = None
    helpers = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_check_moe_zero2_config"
    ]
    module = ast.fix_missing_locations(ast.Module(body=[*helpers, constructor], type_ignores=[]))
    namespace = {"get_dist_logger": lambda: SimpleNamespace(warning=lambda *args, **kwargs: None)}
    exec(compile(module, str(path), "exec"), namespace)
    options = dict(tp_size=1, pp_size=1, ep_size=2)
    options.update(kwargs)
    return namespace["__init__"](SimpleNamespace(), **options)


def test_stage2_is_not_silently_changed_to_stage1():
    assert _constructor_options(zero_stage=2) == (2, False)


def test_stage2_accepts_two_tensor_shards_with_one_expert_group_member():
    assert _constructor_options(zero_stage=2, tp_size=2, ep_size=1, precision="bf16") == (2, False)


@pytest.mark.parametrize("stage", [0, 1])
def test_stage0_and_stage1_default_options_are_preserved(stage):
    assert _constructor_options(zero_stage=stage) == (stage, False)


def test_stage1_overlap_keeps_existing_protection():
    assert _constructor_options(zero_stage=1, overlap_communication=True) == (1, False)


@pytest.mark.parametrize(
    "options",
    [
        {"tp_size": 2},
        {"tp_size": 4, "ep_size": 1},
        {"pp_size": 2},
        {"overlap_communication": True},
        {"overlap_allgather": True},
        {"enable_sequence_parallelism": True},
        {"fp8_communication": True},
        {"use_fp8": True},
        {"precision": "fp32"},
    ],
)
def test_unsupported_stage2_options_fail_before_distributed_setup(options):
    with pytest.raises(ValueError, match="MoE ZeRO-2"):
        _constructor_options(zero_stage=2, **options)
