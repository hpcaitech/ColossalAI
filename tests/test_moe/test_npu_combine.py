"""CPU tests validate autograd math; only the NPU tests compile the fused forward."""

import importlib
import re

import pytest
import torch

from colossalai.moe._npu_combine import _combine_backward, _validate_inputs, npu_hf_eager_combine

_DTYPES = [torch.bfloat16, torch.float16, torch.float32]


def _expert_loop(slots, indices, weights):
    """Independent HF-style expert loop, with unique expert ids per token."""
    output = torch.zeros(slots.shape[0], slots.shape[-1], dtype=slots.dtype, device=slots.device)
    for expert in sorted(set(indices.detach().cpu().flatten().tolist())):
        tokens, positions = torch.where(indices == expert)
        weighted = (slots[tokens, positions] * weights[tokens, positions, None]).to(slots.dtype)
        output.index_add_(0, tokens, weighted)
    return output


def _inputs(dtype, weight_dtype, top_k=2, hidden=33, device="cpu"):
    generator = torch.Generator().manual_seed(731)
    slots = torch.randn(3, top_k, hidden, generator=generator).to(device=device, dtype=dtype).requires_grad_()
    weights = torch.rand(3, top_k, generator=generator).to(device=device, dtype=weight_dtype).requires_grad_()
    indices = torch.tensor([list(reversed(range(top_k)))] * 3, dtype=torch.int64, device=device)
    upstream = torch.randn(3, hidden, generator=generator).to(device=device, dtype=dtype)
    return slots, indices, weights, upstream


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("weight_dtype", _DTYPES)
@pytest.mark.parametrize("top_k", [1, 2, 8])
def test_backward_matches_real_expert_loop_autograd_on_cpu(dtype, weight_dtype, top_k):
    slots, indices, weights, upstream = _inputs(dtype, weight_dtype, top_k)
    expected = torch.autograd.grad(_expert_loop(slots, indices, weights), (slots, weights), upstream)
    actual = _combine_backward(upstream, slots, weights, True, True)
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference, atol=0, rtol=0)


@pytest.mark.parametrize("need_slots,need_weights", [(True, False), (False, True), (False, False)])
def test_backward_only_returns_requested_gradients(need_slots, need_weights):
    slots, _, weights, upstream = _inputs(torch.bfloat16, torch.float32)
    grad_slots, grad_weights = _combine_backward(upstream, slots, weights, need_slots, need_weights)
    assert (grad_slots is not None) == need_slots
    assert (grad_weights is not None) == need_weights


@pytest.mark.parametrize("top_k", [0, 9])
def test_unknown_top_k_is_rejected(top_k):
    with pytest.raises(ValueError, match="top-k"):
        _validate_inputs(torch.empty(2, top_k, 3), torch.empty(2, top_k, dtype=torch.int64), torch.empty(2, top_k))


@pytest.mark.parametrize("case", ["shape", "index_dtype", "slot_dtype", "weight_dtype", "layout"])
def test_invalid_inputs_are_rejected(case):
    slots, indices, weights, _ = _inputs(torch.bfloat16, torch.float32)
    if case == "shape":
        weights = weights[:, :1]
    elif case == "index_dtype":
        indices = indices.float()
    elif case == "slot_dtype":
        slots = slots.double()
    elif case == "weight_dtype":
        weights = weights.double()
    else:
        slots = slots.transpose(0, 1).contiguous().transpose(0, 1)
    with pytest.raises((ValueError, TypeError)):
        _validate_inputs(slots, indices, weights)


def test_npu_entry_rejects_cpu_without_importing_triton(monkeypatch):
    slots, indices, weights, _ = _inputs(torch.bfloat16, torch.bfloat16)
    original = importlib.import_module

    def guarded_import(name, *args, **kwargs):
        assert not name.startswith("triton"), "CPU input must fail before optional Triton import"
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", guarded_import)
    with pytest.raises(ValueError, match="NPU"):
        npu_hf_eager_combine(slots, indices, weights)


@pytest.fixture
def npu_device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires a real NPU and triton-ascend")
    return "npu"


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("weight_dtype", _DTYPES)
@pytest.mark.parametrize("top_k,hidden", [(1, 1), (2, 33), (8, 129)])
def test_npu_fused_forward_and_full_autograd_match_hf(dtype, weight_dtype, top_k, hidden, npu_device):
    slots, indices, weights, upstream = _inputs(dtype, weight_dtype, top_k, hidden, npu_device)
    reference_slots = slots.detach().clone().requires_grad_()
    reference_weights = weights.detach().clone().requires_grad_()
    expected = _expert_loop(reference_slots, indices, reference_weights)
    actual = npu_hf_eager_combine(slots, indices, weights)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual_grads = torch.autograd.grad(actual, (slots, weights), upstream)
    expected_grads = torch.autograd.grad(expected, (reference_slots, reference_weights), upstream)
    for result, reference in zip(actual_grads, expected_grads):
        torch.testing.assert_close(result, reference, atol=0, rtol=0)


@pytest.mark.parametrize("dtype,large", [(torch.bfloat16, 16384), (torch.float16, 16384), (torch.float32, 2**25)])
def test_npu_forward_rounds_each_expert_addition_in_global_expert_order(dtype, large, npu_device):
    slots = torch.tensor([[[large], [-large], [1]]], dtype=dtype, device=npu_device)
    indices = torch.tensor([[2, 1, 0]], dtype=torch.int64, device=npu_device)
    weights = torch.ones(1, 3, dtype=dtype, device=npu_device)
    expected = _expert_loop(slots, indices, weights)
    assert expected.item() == 0
    assert (slots.float() * weights.float().unsqueeze(-1)).sum(1).item() == 1
    torch.testing.assert_close(npu_hf_eager_combine(slots, indices, weights), expected, atol=0, rtol=0)


def test_npu_empty_tokens_keep_both_autograd_paths(npu_device):
    slots = torch.empty(0, 2, 33, device=npu_device, dtype=torch.bfloat16, requires_grad=True)
    indices = torch.empty(0, 2, device=npu_device, dtype=torch.int64)
    weights = torch.empty(0, 2, device=npu_device, dtype=torch.float32, requires_grad=True)
    output = npu_hf_eager_combine(slots, indices, weights)
    assert output.shape == (0, 33)
    output.sum().backward()
    assert slots.grad is not None and weights.grad is not None


@pytest.mark.parametrize("dtype", _DTYPES)
def test_npu_stable_duplicate_routes_and_different_token_orders(dtype, npu_device):
    from colossalai.moe._combine import hf_eager_combine

    slots, _, weights, upstream = _inputs(dtype, torch.float32, top_k=4, device=npu_device)
    indices = torch.tensor([[7, 0, 7, 3], [1, 5, 0, 1], [9, 3, 2, 7]], device=npu_device)
    reference_slots = slots.detach().clone().requires_grad_()
    reference_weights = weights.detach().clone().requires_grad_()
    # The shared contract defines equal expert ids by stable slot order; HF's
    # duplicate-index atomic index_add is not used as a deterministic oracle.
    expected = hf_eager_combine(reference_slots, indices, reference_weights)
    actual = npu_hf_eager_combine(slots, indices, weights)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual_grads = torch.autograd.grad(actual, (slots, weights), upstream)
    expected_grads = torch.autograd.grad(expected, (reference_slots, reference_weights), upstream)
    for result, reference in zip(actual_grads, expected_grads):
        torch.testing.assert_close(result, reference, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_npu_multiblock_hidden_and_tail_mask(dtype, npu_device):
    slots, indices, weights, upstream = _inputs(dtype, dtype, top_k=8, hidden=513, device=npu_device)
    reference_slots = slots.detach().clone().requires_grad_()
    reference_weights = weights.detach().clone().requires_grad_()
    expected = _expert_loop(reference_slots, indices, reference_weights)
    actual = npu_hf_eager_combine(slots, indices, weights)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual_grads = torch.autograd.grad(actual, (slots, weights), upstream)
    expected_grads = torch.autograd.grad(expected, (reference_slots, reference_weights), upstream)
    for result, reference in zip(actual_grads, expected_grads):
        torch.testing.assert_close(result, reference, atol=0, rtol=0)


def _audit_compiled_address_ir(ir):
    """Trace this kernel's TTIR addresses, allowing proven bounded i32 tails.

    A compiler may factor ``token*K + slot`` into two addptr operations. The
    growing base must be computed in i64; a constant/select-bounded slot need
    not be. Loaded expert ids and selection predicates are not affine grid
    offsets, so a select's bounds/provenance come from its two value branches.
    """
    signature = ir.split("tt.func", 1)[1].split("{", 1)[0]
    pointer_roots = {name: {name} for name in re.findall(r"(%\w+)\s*:\s*!tt\.ptr<", signature)}
    expected_roots = set(pointer_roots)
    facts, wide_roots = {}, set()
    address_count = wide_products = narrow_offsets = 0
    for line in ir.splitlines():
        match = re.match(r"\s*(%\w+) = (.*)", line)
        if not match:
            continue
        name, operation = match.groups()
        operation = operation.split(" loc(")[0]
        operands = re.findall(r"%\w+", operation)
        widths = re.findall(r"i(32|64)\b", operation.rpartition(":")[2])
        bits = int(widths[-1]) if widths else None
        sources = [facts.get(operand, (False, None, None)) for operand in operands]
        grid, bounds = False, None
        if operation.startswith("tt.addptr"):
            assert operands[0] in pointer_roots, f"unknown pointer base: {line}"
            grid, bounds, offset_bits = facts.get(operands[1], (False, None, None))
            if offset_bits != 64:
                assert offset_bits == 32 and not grid and bounds is not None, f"unproven bounded i32 offset: {line}"
                assert -(2**31) <= bounds[0] <= bounds[1] < 2**31, f"bounded i32 offset overflows: {line}"
                narrow_offsets += 1
            elif grid:
                wide_roots.update(pointer_roots[operands[0]])
            pointer_roots[name] = pointer_roots[operands[0]]
            address_count += 1
            continue
        if operation.startswith(("tt.splat", "tt.broadcast")) and operands[0] in pointer_roots:
            pointer_roots[name] = pointer_roots[operands[0]]
            continue
        if operation.startswith("tt.get_program_id"):
            grid = True
        elif operation.startswith("tt.make_range"):
            start = int(re.search(r"start\s*=\s*(\d+)", operation)[1])
            end = int(re.search(r"end\s*=\s*(\d+)", operation)[1])
            bounds = (start, end - 1)
        elif operation.startswith("arith.constant") and bits:
            constant = re.search(r"arith.constant\s+(?:dense<)?(-?\d+)", operation)
            if constant:
                bounds = (int(constant[1]), int(constant[1]))
        elif operation.startswith("arith.select"):
            branches = sources[1:]
            grid = any(source[0] for source in branches)
            if len(branches) == 2 and all(source[1] is not None for source in branches):
                bounds = (min(source[1][0] for source in branches), max(source[1][1] for source in branches))
        elif operation.startswith(("arith.extsi", "arith.extui", "arith.trunci", "tt.splat", "tt.broadcast")):
            grid, bounds, _ = sources[0]
            if grid and operation.startswith("arith.trunci"):
                assert bits == 64, f"grid-derived address narrowed before i64 arithmetic: {line}"
        elif operation.startswith(("arith.addi", "arith.muli", "arith.subi", "arith.shli")):
            grid = any(source[0] for source in sources)
            if grid:
                assert bits == 64, f"grid-derived arithmetic must use i64 before multiplication/addition: {line}"
                wide_products += int(operation.startswith("arith.muli"))
            if len(sources) == 2 and all(source[1] is not None for source in sources):
                (a, b), (c, d) = (source[1] for source in sources)
                if operation.startswith("arith.addi"):
                    bounds = (a + c, b + d)
                elif operation.startswith("arith.subi"):
                    bounds = (a - d, b - c)
                elif operation.startswith("arith.muli"):
                    products = (a * c, a * d, b * c, b * d)
                    bounds = (min(products), max(products))
        facts[name] = (grid, bounds, bits)
    assert (
        expected_roots and wide_roots == expected_roots
    ), f"unproven grid-derived pointer roots: {expected_roots - wide_roots}"
    assert address_count >= 4 and wide_products >= 1
    return {"wide_pointer_roots": wide_roots, "bounded_narrow_offsets": narrow_offsets}


def _address_ir_fixture(base="wide", tail="bounded"):
    prefix = """
    tt.func @combine(%Slots: !tt.ptr<bf16>, %Indices: !tt.ptr<i64>,
                     %Weights: !tt.ptr<bf16>, %Output: !tt.ptr<bf16>) {
      %token = tt.get_program_id x : i32
      %token64 = arith.extsi %token : i32 to i64
      %eight = arith.constant 8 : i64
      %seven = arith.constant 7 : i32
      %zero = arith.constant 0 : i32
      %condition = arith.cmpi sgt, %token64, %eight : i64
    """
    if base == "narrow_then_extend":
        prefix += """
      %eight32 = arith.constant 8 : i32
      %early = arith.muli %token, %eight32 : i32
      %base = arith.extsi %early : i32 to i64
        """
    elif base == "decoy":
        prefix += """
      %unused_wide = arith.muli %token64, %eight : i64
      %base = arith.constant 0 : i64
        """
    else:
        prefix += "%base = arith.muli %token64, %eight : i64\n"
    if tail == "bounded":
        prefix += "%slot = arith.select %condition, %zero, %seven : i32\n"
    else:
        prefix += "%slot = tt.load %Indices : !tt.ptr<i32>\n"
    return (
        prefix
        + """
      %slots_base = tt.addptr %Slots, %base : !tt.ptr<bf16>, i64
      %indices_base = tt.addptr %Indices, %base : !tt.ptr<i64>, i64
      %weights_base = tt.addptr %Weights, %base : !tt.ptr<bf16>, i64
      %weight = tt.addptr %weights_base, %slot : !tt.ptr<bf16>, i32
      %output_base = tt.addptr %Output, %base : !tt.ptr<bf16>, i64
    }
    """
    )


def test_ir_audit_accepts_wide_bases_and_bounded_slot_offsets():
    result = _audit_compiled_address_ir(_address_ir_fixture())
    assert result["wide_pointer_roots"] == {"%Slots", "%Indices", "%Weights", "%Output"}
    assert result["bounded_narrow_offsets"] == 1


def test_ir_audit_rejects_narrow_multiply_before_extension():
    with pytest.raises(AssertionError, match="grid-derived.*i64"):
        _audit_compiled_address_ir(_address_ir_fixture(base="narrow_then_extend"))


def test_ir_audit_rejects_unbounded_narrow_tail_despite_wide_base():
    with pytest.raises(AssertionError, match="bounded.*i32"):
        _audit_compiled_address_ir(_address_ir_fixture(tail="unknown"))


def test_ir_audit_rejects_unrelated_wide_arithmetic_as_address_proof():
    with pytest.raises(AssertionError, match="pointer roots"):
        _audit_compiled_address_ir(_address_ir_fixture(base="decoy"))


def test_npu_compiled_address_products_use_int64(npu_device, tmp_path):
    from colossalai.moe._npu_combine import _load_forward_kernel

    slots, indices, weights, _ = _inputs(torch.bfloat16, torch.bfloat16, top_k=8, hidden=513, device=npu_device)
    output = slots.new_empty((slots.shape[0], slots.shape[-1]))
    triton, kernel = _load_forward_kernel()
    compiled = kernel[(slots.shape[0], triton.cdiv(513, 256))](
        slots, indices, weights, output, H=513, K=8, BLOCK=256, enable_fp_fusion=False
    )
    torch.npu.synchronize()
    ir = compiled.asm["ttir"]
    (tmp_path / "combine-k8-h513.ttir").write_text(ir, encoding="utf-8")
    # Check def-use chains, including legal i64-base + bounded-i32-slot factoring.
    _audit_compiled_address_ir(ir)
