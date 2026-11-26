import importlib
import inspect
import warnings
from functools import lru_cache

import pytest
import torch
import torch.nn.functional as F

from colossalai.shardformer.layer import chunked_gated_delta_rule, naive_gated_delta_rule
from colossalai.shardformer.layer.gated_delta_rule import SCANS, SOLVERS
from tests.kit.numerics import assert_aligned, run_fwd_bwd, tensor_metrics

# Two chunks, the second partial, which is what makes the carried state and the tail observable.
MAIN = {"batch": 2, "heads": 4, "seq_len": 96, "key_dim": 16, "value_dim": 16}
MAIN_CHUNK = 64

SMALL = {"batch": 1, "heads": 2, "seq_len": 24, "key_dim": 8, "value_dim": 8}
SMALL_CHUNK = 8

# gradcheck's dial: the smallest shape with >1 chunk, ``value_dim != key_dim`` so the backward cannot confuse them.
TINY = {"batch": 1, "heads": 1, "seq_len": 8, "key_dim": 4, "value_dim": 3}
TINY_CHUNK = 4

# ``Dk != Dv`` turns a transposed state or a wrong split of the one solve into a shape mismatch, not a wrong number.
# 24 in chunks of 16 is one partial chunk; in chunks of 32, one padded chunk (the one-chunk branch of ``assoc``).
RECTANGULAR = {"batch": 1, "heads": 2, "seq_len": 24, "key_dim": 8, "value_dim": 12}
RECTANGULAR_CHUNKS = (16, 32)
RECTANGULAR_PARTIAL_CHUNK = 16

DIFFERENTIABLE = ("query", "key", "value", "g", "beta", "initial_state")

# Spelled out rather than imported, so a name dropped from the module shrinks this and fails; a name added without a
# row here is caught by test_the_tested_solvers_and_scans_are_all_of_them.
SOLVER_IDS = ("blocked_inverse", "forward_substitution")
SCAN_IDS = ("serial", "hoisted", "assoc")

# Every tensor a three-leg run must have compared, so a comparison that covered nothing cannot pass for free.
ENTRY_NAMES = {"out/0", "out/1", "grad/query", "grad/key", "grad/value", "grad/g", "grad/beta", "grad/initial_state"}


def _dial(base, **overrides):
    return {**base, **overrides}


def _inputs(
    batch,
    heads,
    seq_len,
    key_dim,
    value_dim,
    seed=0,
    with_initial_state=True,
    output_final_state=True,
    decay_scale=0.05,
):
    generator = torch.Generator().manual_seed(seed)

    def normal(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float64)

    inputs = {
        # unit norm, or the recurrence diverges silently; see gated_delta_rule's module docstring
        "query": F.normalize(normal(batch, seq_len, heads, key_dim), dim=-1),
        "key": F.normalize(normal(batch, seq_len, heads, key_dim), dim=-1),
        "value": normal(batch, seq_len, heads, value_dim),
        "g": -F.softplus(normal(batch, seq_len, heads)) * decay_scale,
        "beta": torch.sigmoid(normal(batch, seq_len, heads)),
        "output_final_state": output_final_state,
    }
    if with_initial_state:
        inputs["initial_state"] = normal(batch, heads, key_dim, value_dim)
    return inputs


def _naive(compute_dtype=None):
    def run(**inputs):
        return naive_gated_delta_rule(**inputs, compute_dtype=compute_dtype)

    run.__qualname__ = f"naive_gated_delta_rule(compute_dtype={compute_dtype})"
    return run


def _chunked(solver="blocked_inverse", scan="hoisted", chunk_size=MAIN_CHUNK, compute_dtype=None):
    def run(**inputs):
        return chunked_gated_delta_rule(
            **inputs,
            chunk_size=chunk_size,
            solver=solver,
            scan=scan,
            compute_dtype=compute_dtype,
        )

    run.__qualname__ = f"chunked_gated_delta_rule({solver}, {scan}, chunk_size={chunk_size})"
    return run


def _small_naive(compute_dtype=None):
    return _naive(compute_dtype)


def _small_chunked(compute_dtype=None):
    return _chunked(chunk_size=SMALL_CHUNK, compute_dtype=compute_dtype)


IMPLEMENTATIONS = [pytest.param(_small_naive, id="naive"), pytest.param(_small_chunked, id="chunked")]


# 1. The interface and the conventions


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("output_final_state", [False, True])
def test_shapes_and_the_optional_final_state(implementation, output_final_state):
    inputs = _inputs(**SMALL, output_final_state=output_final_state)
    function = implementation()

    out, final_state = function(**inputs)

    assert out.shape == (SMALL["batch"], SMALL["seq_len"], SMALL["heads"], SMALL["value_dim"])
    if not output_final_state:
        assert final_state is None, "output_final_state=False must return None, not a state nobody asked for"
        return
    assert final_state.shape == (SMALL["batch"], SMALL["heads"], SMALL["key_dim"], SMALL["value_dim"])
    # Returning the state must not be a different code path: the output may not depend on whether it was asked for.
    without, _ = function(**_dial(inputs, output_final_state=False))
    assert torch.equal(out, without)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize(
    "dtype, compute_dtype",
    [
        (torch.bfloat16, None),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float32),
    ],
    ids=["bf16", "bf16-computed-in-fp32", "fp32-computed-in-fp32"],
)
def test_the_output_dtype_is_the_input_dtype(implementation, dtype, compute_dtype):
    """``compute_dtype`` moves where the arithmetic happens; what comes out keeps the input dtype, or the layer's
    next matmul would silently promote."""
    inputs = {name: value.to(dtype) if torch.is_tensor(value) else value for name, value in _inputs(**SMALL).items()}

    out, final_state = implementation(compute_dtype)(**inputs)

    assert out.dtype is dtype
    assert final_state.dtype is dtype
    assert torch.isfinite(out).all()
    assert torch.isfinite(final_state).all()


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_compute_dtype_decides_the_arithmetic_and_not_only_the_signature(implementation):
    """Casting bfloat16 to float32 is lossless, so ``compute_dtype=torch.float32`` on bfloat16 inputs must equal
    those inputs promoted to float32 bit for bit, and the two recipes must be distinguishable at this shape at all
    (or the first half would hold for an implementation that ignores the argument)."""
    low = {
        name: value.to(torch.bfloat16) if torch.is_tensor(value) else value for name, value in _inputs(**SMALL).items()
    }
    promoted = {name: value.float() if torch.is_tensor(value) else value for name, value in low.items()}

    computed_out, computed_state = implementation(torch.float32)(**low)
    native_out, native_state = implementation(None)(**low)
    promoted_out, promoted_state = implementation(None)(**promoted)

    assert torch.equal(computed_out, promoted_out.to(torch.bfloat16)), "compute_dtype did not reach the arithmetic"
    assert torch.equal(computed_state, promoted_state.to(torch.bfloat16)), "compute_dtype did not reach the state"
    assert not torch.equal(native_out, computed_out), "the two recipes are indistinguishable at this shape"
    assert not torch.equal(native_state, computed_state), "the two recipes are indistinguishable at this shape"


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_scale_multiplies_the_query_and_nothing_else(implementation):
    inputs = _inputs(**SMALL)
    default = SMALL["key_dim"] ** -0.5
    function = implementation()

    out_default, state_default = function(**inputs)
    out_explicit, state_explicit = function(**inputs, scale=default)
    out_doubled, state_doubled = function(**inputs, scale=2 * default)

    torch.testing.assert_close(out_explicit, out_default, rtol=1e-14, atol=0.0)
    torch.testing.assert_close(state_explicit, state_default, rtol=1e-14, atol=0.0)
    torch.testing.assert_close(out_doubled, 2 * out_default, rtol=1e-14, atol=0.0)
    assert torch.equal(state_doubled, state_default), "scale must not reach the state"


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_the_query_and_key_are_not_normalised_inside(implementation):
    inputs = _inputs(**SMALL)
    function = implementation()
    out, _ = function(**inputs)

    # Halved rather than doubled, so ``1 - beta ||k||^2`` stays inside (0, 1) and this reports the convention, never
    # a divergence of the recurrence.
    halved_key, _ = function(**_dial(inputs, key=inputs["key"] * 0.5))
    halved_query, _ = function(**_dial(inputs, query=inputs["query"] * 0.5))

    assert not torch.allclose(out, halved_key, rtol=1e-3, atol=1e-6), "the key must not be normalised inside"
    assert not torch.allclose(out, halved_query, rtol=1e-3, atol=1e-6), "the query must not be normalised inside"


def test_a_chunk_size_that_is_not_a_power_of_two_falls_back_and_says_so():
    inputs = _inputs(**_dial(SMALL, seq_len=60))
    expected_out, expected_state = naive_gated_delta_rule(**inputs)

    # The warning must name the solver that actually ran; either spelling is accepted.
    with pytest.warns(UserWarning, match=r"forward[ _]substitution"):
        out, final_state = chunked_gated_delta_rule(**inputs, chunk_size=48, solver="blocked_inverse")

    torch.testing.assert_close(out, expected_out, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(final_state, expected_state, rtol=1e-10, atol=1e-12)

    # The control: the solver that needs no fallback must not warn, or the warning carries no information.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        chunked_gated_delta_rule(**inputs, chunk_size=48, solver="forward_substitution")
    unexpected = [str(entry.message) for entry in caught if issubclass(entry.category, UserWarning)]
    assert not unexpected, f"forward_substitution warned about a chunk size it handles: {unexpected}"


def _query_is_three_dimensional(inputs):
    batch, seq_len, heads, key_dim = inputs["query"].shape
    return _dial(inputs, query=inputs["query"].reshape(batch, seq_len, heads * key_dim))


def _fewer_key_heads_than_query_heads(inputs):
    return _dial(inputs, key=inputs["key"][:, :, :1], value=inputs["value"][:, :, :1])


def _key_dim_differs_from_the_query(inputs):
    return _dial(inputs, key=torch.cat([inputs["key"], inputs["key"][..., :1]], dim=-1))


def _g_is_one_step_short(inputs):
    return _dial(inputs, g=inputs["g"][:, :-1])


def _the_initial_state_has_the_wrong_shape(inputs):
    return _dial(inputs, initial_state=inputs["initial_state"][..., :1])


MALFORMED = [
    pytest.param(_query_is_three_dimensional, id="query-is-3d"),
    pytest.param(_fewer_key_heads_than_query_heads, id="fewer-key-heads"),
    pytest.param(_key_dim_differs_from_the_query, id="key-dim-mismatch"),
    pytest.param(_g_is_one_step_short, id="g-one-step-short"),
    pytest.param(_the_initial_state_has_the_wrong_shape, id="initial-state-mis-shaped"),
]


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("mutate", MALFORMED)
def test_malformed_inputs_are_rejected(implementation, mutate):
    with pytest.raises(ValueError):
        implementation()(**mutate(_inputs(**SMALL)))


@pytest.mark.parametrize(
    "arguments",
    [
        {"solver": "nonesuch"},
        {"scan": "nonesuch"},
        {"chunk_size": 0},
        {"chunk_size": -8},
    ],
    ids=["unknown-solver", "unknown-scan", "chunk-size-zero", "chunk-size-negative"],
)
def test_unusable_chunked_arguments_are_rejected(arguments):
    with pytest.raises(ValueError):
        chunked_gated_delta_rule(**_inputs(**SMALL), **_dial({"chunk_size": SMALL_CHUNK}, **arguments))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_non_floating_arguments_are_rejected(implementation):
    inputs = _inputs(**SMALL)

    with pytest.raises(TypeError):
        implementation()(**_dial(inputs, g=inputs["g"].to(torch.int64)))
    with pytest.raises(TypeError):
        implementation()(**_dial(inputs, initial_state=inputs["initial_state"].to(torch.int64)))
    with pytest.raises(TypeError):
        implementation(torch.int64)(**inputs)


def test_the_tested_solvers_and_scans_are_all_of_them():
    assert set(SOLVERS) == set(SOLVER_IDS), f"module exposes {SOLVERS}, this file runs {SOLVER_IDS}"
    assert set(SCANS) == set(SCAN_IDS), f"module exposes {SCANS}, this file runs {SCAN_IDS}"


# 2. The chunked form against the recurrence: the three-leg criterion at low precision, exact equality in float64


@lru_cache(maxsize=None)
def _truth():
    return run_fwd_bwd(_naive(), _inputs(**MAIN), torch.float64, role="truth")


@lru_cache(maxsize=None)
def _baseline(dtype, compute_dtype):
    return run_fwd_bwd(_naive(compute_dtype), _inputs(**MAIN), dtype, role="ref")


# One row per solver x scan pair, spread over the dtypes and compute_dtypes so all four combinations appear; the full
# 24-row product does not fit the timeout. The solver x scan product is covered in full in float64 below.
CRITERION_CASES = [
    ("blocked_inverse", "serial", torch.bfloat16, None),
    ("blocked_inverse", "hoisted", torch.bfloat16, torch.float32),
    ("blocked_inverse", "assoc", torch.bfloat16, None),
    ("forward_substitution", "serial", torch.float32, torch.float32),
    ("forward_substitution", "hoisted", torch.float32, None),
    ("forward_substitution", "assoc", torch.bfloat16, torch.float32),
]


@pytest.mark.parametrize("solver, scan, dtype, compute_dtype", CRITERION_CASES)
def test_the_chunked_form_matches_the_recurrence_within_the_baseline_error(solver, scan, dtype, compute_dtype):
    # compute_dtype is set on the reference leg too, or the baseline measures a different recipe than the one judged;
    # the truth leg stays float64.
    truth = _truth()
    reference = _baseline(dtype, compute_dtype)
    test = run_fwd_bwd(_chunked(solver, scan, compute_dtype=compute_dtype), _inputs(**MAIN), dtype, role="test")

    report = assert_aligned(test, reference, truth)
    assert {entry.name for entry in report.entries} == ENTRY_NAMES


@lru_cache(maxsize=None)
def _rectangular_recurrence():
    inputs = _inputs(**RECTANGULAR, seed=3)
    return inputs, naive_gated_delta_rule(**inputs)


@pytest.mark.parametrize("chunk_size", RECTANGULAR_CHUNKS)
@pytest.mark.parametrize("scan", SCAN_IDS)
@pytest.mark.parametrize("solver", SOLVER_IDS)
def test_every_solver_and_scan_reproduces_the_recurrence_in_float64(solver, scan, chunk_size):
    """Every solver x scan pair at ``Dk != Dv`` with a padded last chunk, to equality in float64 -- the two forms
    are the same arithmetic reordered, so ``rtol=1e-11`` is far tighter than any reordering could survive. Shapes
    and ``final_state`` are asserted because that is where a transposed state or mishandled padding shows."""
    inputs, (expected_out, expected_state) = _rectangular_recurrence()
    batch, seq_len, heads = RECTANGULAR["batch"], RECTANGULAR["seq_len"], RECTANGULAR["heads"]
    key_dim, value_dim = RECTANGULAR["key_dim"], RECTANGULAR["value_dim"]

    # The reference's own shapes first: an expectation read off a wrongly shaped reference proves nothing.
    assert expected_out.shape == (batch, seq_len, heads, value_dim)
    assert expected_state.shape == (batch, heads, key_dim, value_dim)

    out, final_state = chunked_gated_delta_rule(**inputs, chunk_size=chunk_size, solver=solver, scan=scan)

    assert out.shape == expected_out.shape
    assert final_state.shape == expected_state.shape
    torch.testing.assert_close(out, expected_out, rtol=1e-11, atol=1e-13)
    torch.testing.assert_close(final_state, expected_state, rtol=1e-11, atol=1e-13)


# 3. Negative controls: the same criterion has to reject implementations that are known to be wrong


def _reference_recurrence(bug=None, chunk_size=SMALL_CHUNK):
    """The recurrence written step by step in the test file, optionally with one named bug injected.

    ``bug=None`` is a third independent implementation sharing no line with either function under test, so the
    criterion accepting it is also what says the product's own step-by-step recurrence is right. The state is held in
    the ``[Dk, Dv]`` layout the interface returns, so the projector multiplies from the left and the read-out
    transposes.
    """

    def run(query, key, value, g, beta, scale=None, initial_state=None, output_final_state=False):
        batch, seq_len, heads, key_dim = query.shape
        if scale is None:
            scale = key_dim**-0.5
        if initial_state is None:
            state = torch.zeros(batch, heads, key_dim, value.shape[-1], dtype=query.dtype)
        else:
            state = initial_state
        outputs = []
        for step in range(seq_len):
            previous = state
            k_column = key[:, step].unsqueeze(-1)
            v_row = value[:, step].unsqueeze(-2)
            q_column = (query[:, step] * scale).unsqueeze(-1)
            beta_step = beta[:, step].unsqueeze(-1).unsqueeze(-1)
            decay = g[:, step].exp().unsqueeze(-1).unsqueeze(-1)
            if bug == "no_decay_between_chunks" and step % chunk_size == 0:
                # forgetting exp(sum g) on the state carried into each chunk
                decay = torch.ones_like(decay)
            projected = previous - beta_step * (k_column @ (k_column.transpose(-1, -2) @ previous))
            written = beta_step * (k_column @ v_row)
            if bug == "gate_outside_the_parenthesis":
                state = decay * (projected + written)
            else:
                state = decay * projected + written
            read_from = previous if bug == "read_before_the_update" else state
            outputs.append((read_from.transpose(-1, -2) @ q_column).squeeze(-1))
        out = torch.stack(outputs, dim=1)
        if bug == "output_off_by_a_thousandth":
            out = out * 1.001
        return out, (state if output_final_state else None)

    run.__qualname__ = f"reference_recurrence({bug or 'correct'})"
    return run


@lru_cache(maxsize=None)
def _small_truth():
    return run_fwd_bwd(_naive(), _inputs(**SMALL), torch.float64, role="truth")


@lru_cache(maxsize=None)
def _small_baseline(dtype):
    return run_fwd_bwd(_naive(), _inputs(**SMALL), dtype, role="ref")


@pytest.mark.parametrize(
    "bug",
    [
        None,
        "gate_outside_the_parenthesis",
        "read_before_the_update",
        "output_off_by_a_thousandth",
        "no_decay_between_chunks",
    ],
    ids=["correct", "gate-outside", "read-before-update", "output-times-1.001", "no-decay-between-chunks"],
)
def test_the_criterion_rejects_known_wrong_recurrences(bug):
    # In float32, not bfloat16: bfloat16's ~4e-3 rounding would swallow the 1e-3 perturbations, so the controls run
    # where the criterion can see them.
    candidate = run_fwd_bwd(_reference_recurrence(bug), _inputs(**SMALL), torch.float32, role="test")
    truth, reference = _small_truth(), _small_baseline(torch.float32)

    if bug is None:
        report = assert_aligned(candidate, reference, truth)
        assert {entry.name for entry in report.entries} == ENTRY_NAMES
        return
    with pytest.raises(AssertionError):
        assert_aligned(candidate, reference, truth)


# 4. gradcheck: the gradients against central differences, at the smallest shape

# Tighter than gradcheck's defaults (rtol 1e-3, atol 1e-5) because the control below makes the gradients wrong by
# 1e-3; the floor is the central difference's own ~2e-10 round-off, so rtol 1e-6 leaves four orders of margin.
GRADCHECK_TOLERANCES = {"atol": 1e-8, "rtol": 1e-6}


def _gradcheck_subject(solver, scan):
    inputs = _inputs(**TINY, seed=7)
    function = _chunked(solver, scan, chunk_size=TINY_CHUNK)

    def forward(*arguments):
        return function(**dict(zip(DIFFERENTIABLE, arguments)), output_final_state=True)

    tensors = tuple(inputs[name].clone().requires_grad_(True) for name in DIFFERENTIABLE)
    return forward, tensors


@pytest.mark.parametrize("scan", SCAN_IDS)
@pytest.mark.parametrize("solver", SOLVER_IDS)
def test_gradcheck_at_the_smallest_shape(solver, scan):
    # Both outputs, all six differentiable inputs, float64; fast_mode projects the jacobian onto random vectors.
    forward, tensors = _gradcheck_subject(solver, scan)

    assert torch.autograd.gradcheck(forward, tensors, fast_mode=True, **GRADCHECK_TOLERANCES)


class _GradientOffByAThousandth(torch.autograd.Function):
    """A correct forward whose gradients are 0.1% too large, so gradcheck has to notice.

    ``retain_graph=True`` is load-bearing: gradcheck backpropagates the one forward several times, and without it the
    second call would raise, failing the test for the wrong reason.
    """

    @staticmethod
    def forward(ctx, function, *tensors):
        with torch.enable_grad():
            # Kept on the context rather than in save_for_backward, because what backward needs is the graph.
            ctx.detached_inputs = tuple(tensor.detach().requires_grad_(True) for tensor in tensors)
            ctx.graph_outputs = function(*ctx.detached_inputs)
        return tuple(output.detach() for output in ctx.graph_outputs)

    @staticmethod
    def backward(ctx, *grad_outputs):
        gradients = torch.autograd.grad(
            ctx.graph_outputs, ctx.detached_inputs, grad_outputs, retain_graph=True, allow_unused=True
        )
        return (None, *(None if gradient is None else gradient * 1.001 for gradient in gradients))


def test_gradcheck_rejects_a_gradient_that_is_off_by_a_thousandth():
    forward, tensors = _gradcheck_subject("blocked_inverse", "hoisted")

    def wrong(*arguments):
        return _GradientOffByAThousandth.apply(forward, *arguments)

    assert not torch.autograd.gradcheck(wrong, tensors, fast_mode=True, raise_exception=False, **GRADCHECK_TOLERANCES)


# 5. Segment consistency: what initial_state and output_final_state are for


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_a_split_run_continues_from_the_final_state(implementation):
    # Split inside a chunk (14 of 24, chunk 8), so a state only right at chunk boundaries fails here.
    split = 14
    inputs = _inputs(**SMALL, with_initial_state=False)
    function = implementation()
    whole_out, whole_state = function(**inputs)

    def half(start, stop):
        return {name: (value[:, start:stop] if torch.is_tensor(value) else value) for name, value in inputs.items()}

    first_out, first_state = function(**half(0, split))
    second_out, second_state = function(**half(split, SMALL["seq_len"]), initial_state=first_state)

    torch.testing.assert_close(torch.cat([first_out, second_out], dim=1), whole_out, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(second_state, whole_state, rtol=1e-10, atol=1e-12)

    # The control: an implementation that ignored initial_state would still match above, so starting from zero must
    # disagree.
    zeroed_out, _ = function(**half(split, SMALL["seq_len"]), initial_state=torch.zeros_like(first_state))
    difference = (zeroed_out - whole_out[:, split:]).abs().max()
    assert difference > 1e-3 * whole_out.abs().max(), "initial_state is not being read"


# 6. Cross-implementation check against flash-linear-attention's own step-by-step implementation


def _fla_naive():
    """fla's own step-by-step gated delta rule, or a skip naming what this build has instead.

    Layout, convention and argument order were established by measurement off CI, not trusted from a default. This
    build's signature is ``(q, k, v, beta, g, ...)`` -- beta before g -- so every argument is bound by keyword;
    positionally they would swap, which neither tensor's [B, T, H] shape would reject. ``head_first`` is passed only
    when present.
    """
    function = None
    for name in ("fla.ops.gated_delta_rule", "fla.ops.gated_delta_rule.naive"):
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        function = getattr(module, "naive_recurrent_gated_delta_rule", None)
        if function is not None:
            break
    if function is None:
        pytest.skip("this fla build exports no naive_recurrent_gated_delta_rule")
    signature = inspect.signature(function)
    # "head_first" is deliberately absent: it is optional; everything here the comparison cannot be made without.
    required = ("q", "k", "v", "g", "beta", "scale", "output_final_state")
    missing = [name for name in required if name not in signature.parameters]
    if missing:
        pytest.skip(f"fla's naive_recurrent_gated_delta_rule{signature} has no {missing}")
    return function, "head_first" in signature.parameters


def test_against_flash_linear_attentions_own_implementation():
    # Float32, not float64: fla's naive casts float64 inputs to float32. The reference pair's own agreement is
    # asserted directly, since two implementations wrong in the same way agree perfectly.
    pytest.importorskip("fla", reason="the cross-implementation check needs flash-linear-attention")
    reference, takes_head_first = _fla_naive()

    inputs = {
        name: value.float() if torch.is_tensor(value) else value
        for name, value in _inputs(**SMALL, with_initial_state=False).items()
    }
    scale = SMALL["key_dim"] ** -0.5
    # Bound by keyword, never positionally: this build's order is (q, k, v, beta, g), so positional arguments would
    # swap g and beta and neither shape would object.
    their_arguments = dict(
        q=inputs["query"],
        k=inputs["key"],
        v=inputs["value"],
        g=inputs["g"],
        beta=inputs["beta"],
        scale=scale,
        output_final_state=True,
    )
    if takes_head_first:
        their_arguments["head_first"] = False
    their_out, their_state = reference(**their_arguments)

    assert their_out.dtype == torch.float32, f"fla's naive returned {their_out.dtype}, not float32"
    our_out, our_state = naive_gated_delta_rule(**inputs, scale=scale)
    chunked_out, chunked_state = chunked_gated_delta_rule(**inputs, scale=scale, chunk_size=SMALL_CHUNK)

    assert their_out.shape == our_out.shape
    assert their_state.shape == our_state.shape
    assert their_out.abs().max().item() > 1e-2, "the fla output is too small for a relative comparison to mean much"

    agreement = tensor_metrics(our_out, their_out).rel_l2
    assert agreement < 1e-5, f"our recurrence and fla's disagree by {agreement:.3e} in float32"
    assert tensor_metrics(our_state, their_state).rel_l2 < 1e-5
    assert tensor_metrics(chunked_out, their_out).rel_l2 < 1e-5
    assert tensor_metrics(chunked_state, their_state).rel_l2 < 1e-5

    # The control for the 1e-5 threshold: 1% off beta is a wrong recurrence, and fla has to see it.
    disturbed_out, _ = naive_gated_delta_rule(**_dial(inputs, beta=inputs["beta"] * 0.99), scale=scale)
    assert tensor_metrics(disturbed_out, their_out).rel_l2 > 1e-5


def _transformers_torch_body():
    module = importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
    dispatched = getattr(module, "torch_chunk_gated_delta_rule", None)
    if dispatched is None:
        pytest.skip("this transformers build exports no torch_chunk_gated_delta_rule")
    function = getattr(dispatched, "__wrapped__", None)
    if function is None:
        pytest.skip(f"torch_chunk_gated_delta_rule{inspect.signature(dispatched)} has no __wrapped__")
    signature = inspect.signature(function)
    required = ("query", "key", "value", "g", "beta", "chunk_size", "initial_state", "output_final_state")
    missing = [name for name in required if name not in signature.parameters]
    if missing:
        pytest.skip(f"transformers' torch_chunk_gated_delta_rule{signature} has no {missing}")
    return function


def test_against_transformers_own_torch_body():
    pytest.importorskip("transformers", reason="the cross-implementation check needs transformers")
    reference = _transformers_torch_body()

    inputs = _inputs(**RECTANGULAR, seed=5)
    # By keyword for the same reason as above, against a different order: the sibling recurrent entry reaches fla's
    # (q, k, v, g, gk, gv, beta, ...), where a positional beta lands in gk and returns without raising.
    their_out, their_state = reference(**inputs, chunk_size=RECTANGULAR_PARTIAL_CHUNK)

    assert their_out.shape == inputs["value"].shape
    assert their_state.shape == inputs["initial_state"].shape
    assert torch.isfinite(their_out).all() and torch.isfinite(their_state).all()
    assert their_out.abs().max().item() > 1e-2, "the reference output is too small for a relative comparison"

    our_out, our_state = naive_gated_delta_rule(**inputs)
    chunked_out, chunked_state = chunked_gated_delta_rule(**inputs, chunk_size=RECTANGULAR_PARTIAL_CHUNK)
    for name, ours in (
        ("naive out", our_out),
        ("naive state", our_state),
        ("chunked out", chunked_out),
        ("chunked state", chunked_state),
    ):
        theirs = their_state if name.endswith("state") else their_out
        agreement = tensor_metrics(ours, theirs).rel_l2
        assert agreement < 1e-5, f"{name} disagrees with transformers' torch body by {agreement:.3e}"

    # The controls for that 1e-5: a 1% error in either gate has to be visible to the comparison.
    for label, broken in (
        ("beta", _dial(inputs, beta=inputs["beta"] * 0.99)),
        ("g", _dial(inputs, g=inputs["g"] * 0.99)),
    ):
        disturbed, _ = naive_gated_delta_rule(**broken)
        seen = tensor_metrics(disturbed, their_out).rel_l2
        assert seen > 1e-5, f"a 1% error in {label} was invisible to the comparison ({seen:.3e})"
