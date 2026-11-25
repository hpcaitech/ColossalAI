"""The gated delta rule in plain PyTorch: a per-token reference and an independently derived chunked form.

The gated delta rule is the linear-attention recurrence of Qwen3.5's attention layers. With state ``S_t`` in
``R^{Dv x Dk}`` and decay ``exp(g_t)`` and ``beta_t`` both in ``(0, 1)``::

    S_t = exp(g_t) * S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T,   o_t = S_t q_t

equation (8) of "Gated Delta Networks" (ICLR 2025, arXiv:2412.06464), with the readout taken after step ``t``.
``g_t`` is the per-step log decay and must be ``<= 0``. The paper's L2 normalisation of ``q``/``k`` is the caller's
job (without it the state diverges); ``scale`` multiplies ``query`` only. Both functions carry the transposed state
``Sk = S^T``, which is also the layout of ``final_state``.

:func:`naive_gated_delta_rule` is the recurrence transcribed as a plain loop over tokens: slow but readable, the
exact reference. :func:`chunked_gated_delta_rule` collapses the in-chunk rank-one updates into one triangular solve
plus matmuls (:data:`SOLVERS`) and a chunk-to-chunk scan (:data:`SCANS`); the derivation is in the pull request
body. Both are pure PyTorch with no device-specific code -- they run on CPU, GPU or NPU, and in float64 as well as
bf16/fp16, which lets the naive form be the float64 truth the chunked form is checked against. The two share only
:func:`_validate_inputs`, so a transposition in one cannot cancel in the other.

Not supported: variable-length packing, and grouped-query attention (the caller expands it, as
``Qwen3_5GatedDeltaNet`` does). ``solver="blocked_inverse"`` needs a power-of-two ``chunk_size``.
"""

import warnings
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

__all__ = ["naive_gated_delta_rule", "chunked_gated_delta_rule"]

#: In-chunk solvers of :func:`chunked_gated_delta_rule`, in order of preference.
SOLVERS = ("blocked_inverse", "forward_substitution")

#: Chunk-to-chunk scans of :func:`chunked_gated_delta_rule`.
SCANS = ("serial", "hoisted", "assoc")


def _validate_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor],
    compute_dtype: Optional[torch.dtype],
) -> None:
    """Check ranks, shapes and dtypes for both implementations; the only code they share, and it computes nothing."""
    for name, tensor in (("query", query), ("key", key), ("value", value), ("g", g), ("beta", beta)):
        if not torch.is_floating_point(tensor):
            raise TypeError(f"{name} must be a floating point tensor, got dtype {tensor.dtype}.")
    if compute_dtype is not None and not (isinstance(compute_dtype, torch.dtype) and compute_dtype.is_floating_point):
        raise TypeError(f"compute_dtype must be a floating point torch.dtype or None, got {compute_dtype!r}.")

    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
        raise ValueError(
            f"query, key and value must be 4D tensors of shape [batch, sequence, heads, head_dim], got shapes "
            f"{tuple(query.shape)}, {tuple(key.shape)} and {tuple(value.shape)}."
        )
    if g.dim() != 3 or beta.dim() != 3:
        raise ValueError(
            f"g and beta must be 3D tensors of shape [batch, sequence, heads], got shapes {tuple(g.shape)} and "
            f"{tuple(beta.shape)}."
        )
    if key.shape != query.shape:
        raise ValueError(
            f"query and key must have the same shape [batch, sequence, heads, head_dim], got {tuple(query.shape)} "
            f"and {tuple(key.shape)}. Grouped-query attention is not expanded here: repeat_interleave key and "
            f"value over the head dimension before calling, as Qwen3_5GatedDeltaNet does."
        )
    if value.shape[:3] != query.shape[:3]:
        raise ValueError(
            f"value must agree with query on batch, sequence and heads, got {tuple(value.shape)} and "
            f"{tuple(query.shape)}. Grouped-query attention is not expanded here: repeat_interleave key and value "
            f"over the head dimension before calling, as Qwen3_5GatedDeltaNet does."
        )
    if g.shape != query.shape[:3] or beta.shape != query.shape[:3]:
        raise ValueError(
            f"g and beta must be the per-step log decay and the per-step beta of every head, i.e. of shape "
            f"{tuple(query.shape[:3])} for query of shape {tuple(query.shape)}, got {tuple(g.shape)} and "
            f"{tuple(beta.shape)}."
        )
    if query.shape[1] == 0:
        raise ValueError(f"the sequence must hold at least one token, got query of shape {tuple(query.shape)}.")

    if initial_state is not None:
        if not torch.is_floating_point(initial_state):
            raise TypeError(f"initial_state must be a floating point tensor, got dtype {initial_state.dtype}.")
        batch, _, heads, head_dim_qk = query.shape
        expected = (batch, heads, head_dim_qk, value.shape[-1])
        if tuple(initial_state.shape) != expected:
            raise ValueError(
                f"initial_state must be the transposed state of shape [batch, heads, head_dim_qk, head_dim_v], "
                f"i.e. {expected} here, got {tuple(initial_state.shape)}. That is the layout final_state is "
                f"returned in."
            )


def naive_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    compute_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """The gated delta rule as a plain loop over tokens: the recurrence transcribed, the reference leg.

    Slow (``T`` sequential steps) by design, so that it reads cleanly against the formula. Returns the output
    ``[batch, sequence, heads, head_dim_v]`` and, when ``output_final_state``, the final state
    ``[batch, heads, head_dim_qk, head_dim_v]`` (else None).

    Args:
        query (torch.Tensor): ``[batch, sequence, heads, head_dim_qk]``, L2-normalised by the caller if the model is.
        key (torch.Tensor): Same shape as ``query``; grouped-query attention already expanded.
        value (torch.Tensor): ``[batch, sequence, heads, head_dim_v]``.
        g (torch.Tensor): Per-step (not cumulative) log decay ``[batch, sequence, heads]``, ``<= 0``, not checked.
        beta (torch.Tensor): Per-step delta rule strength ``[batch, sequence, heads]`` in ``(0, 1)``.
        scale (Optional[float], optional): Query multiplier. Defaults to ``head_dim_qk**-0.5``.
        initial_state (Optional[torch.Tensor], optional): ``[batch, heads, head_dim_qk, head_dim_v]``, else zeros.
        output_final_state (bool, optional): Also return the state after the last token. Defaults to False.
        compute_dtype (Optional[torch.dtype], optional): Dtype the recurrence runs in, result cast back to
            ``query.dtype``. Defaults to None, i.e. ``query.dtype`` throughout.
    """
    _validate_inputs(query, key, value, g, beta, initial_state, compute_dtype)

    batch, sequence, heads, head_dim_qk = query.shape
    head_dim_v = value.shape[-1]
    if scale is None:
        scale = head_dim_qk**-0.5

    # One precision recipe for the whole function; with compute_dtype=None every cast below is a no-op.
    input_dtype = query.dtype
    compute = input_dtype if compute_dtype is None else compute_dtype

    q = query.to(compute) * scale
    k = key.to(compute)
    v = value.to(compute)
    log_decay = g.to(compute)
    strength = beta.to(compute)
    if initial_state is None:
        state = torch.zeros(batch, heads, head_dim_qk, head_dim_v, dtype=compute, device=query.device)
    else:
        state = initial_state.to(compute)

    # Carried transposed as Sk = S^T [batch, heads, head_dim_qk, head_dim_v], using that (I - beta k k^T) is
    # symmetric. Every step rebinds `state` rather than writing in place, so the loop stays differentiable.
    outputs = []
    for t in range(sequence):
        q_t = q[:, t]
        k_t = k[:, t]
        v_t = v[:, t]
        beta_t = strength[:, t].unsqueeze(-1).unsqueeze(-1)
        decay_t = log_decay[:, t].exp().unsqueeze(-1).unsqueeze(-1)

        projected = torch.einsum("bhk,bhkv->bhv", k_t, state)  # k_t^T Sk_{t-1}
        state = decay_t * (state - beta_t * k_t.unsqueeze(-1) * projected.unsqueeze(-2))
        state = state + beta_t * k_t.unsqueeze(-1) * v_t.unsqueeze(-2)
        outputs.append(torch.einsum("bhk,bhkv->bhv", q_t, state))  # readout after the update: o_t = (Sk_t)^T q_t

    out = torch.stack(outputs, dim=1).to(input_dtype)
    return out, (state.to(input_dtype) if output_final_state else None)


def _decay_matrix(cumulative: torch.Tensor, inclusive: bool) -> torch.Tensor:
    """``exp(b_i - b_m)`` on and below the diagonal (``inclusive`` keeps ``i == m``), zero above it.

    Masked with ``-inf`` before the exponential, not zeroed after: above the diagonal ``exp`` would overflow and
    ``inf * 0`` is NaN, while ``exp(-inf)`` is 0 with a 0 gradient.
    """
    chunk = cumulative.shape[-1]
    difference = cumulative.unsqueeze(-1) - cumulative.unsqueeze(-2)  # (i, m) -> b_i - b_m
    index = torch.arange(chunk, device=cumulative.device)
    rows, columns = index.unsqueeze(-1), index.unsqueeze(-2)
    keep = rows >= columns if inclusive else rows > columns
    return difference.masked_fill(~keep, float("-inf")).exp()


def _solve_forward_substitution(strict_lower: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve ``(I + strict_lower) x = rhs`` by forward substitution; the fallback solver.

    Stacks the rows solved so far into a fresh tensor each step instead of writing in place, so it stays
    differentiable, at the cost of ``chunk`` sequential steps. Both unknowns are solved at once by concatenating
    their right-hand sides along the last dimension.
    """
    chunk = rhs.shape[-2]
    rows = [rhs[..., 0, :]]
    for i in range(1, chunk):
        solved = torch.stack(rows, dim=-2)
        rows.append(rhs[..., i, :] - torch.einsum("...j,...jm->...m", strict_lower[..., i, :i], solved))
    return torch.stack(rows, dim=-2)


def _solve_blocked_inverse(strict_lower: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve ``(I + strict_lower) x = rhs`` by building the inverse, doubling the block size from 1 to ``chunk``.

    ``M = [[A, 0], [Cc, B]]`` has ``M^{-1} = [[A^{-1}, 0], [-B^{-1} Cc A^{-1}, B^{-1}]]``; every 1x1 diagonal block
    of a unit lower triangular matrix is 1, so ``log2(chunk)`` batched rounds build the whole inverse. Needs a
    power-of-two ``chunk``, which :func:`chunked_gated_delta_rule` guarantees by falling back beforehand.
    """
    chunk = strict_lower.shape[-1]
    if chunk & (chunk - 1):
        raise ValueError(f"the blocked inverse needs a power-of-two chunk size, got {chunk}.")
    leading = strict_lower.shape[:-2]

    size = 1
    inverse = torch.ones(*leading, chunk, 1, 1, dtype=strict_lower.dtype, device=strict_lower.device)
    while size < chunk:
        blocks = chunk // (2 * size)
        # [..., chunk, chunk] -> [..., row block, row in block, column block, column in block].
        reshaped = strict_lower.reshape(*leading, blocks, 2 * size, blocks, 2 * size)
        # Diagonal blocks via torch.diagonal and movedim (advanced indexing would move the broadcast axis instead).
        diagonal = torch.diagonal(reshaped, dim1=-4, dim2=-2)
        diagonal = diagonal.movedim(-1, -3)  # [..., blocks, 2 size, 2 size]
        lower_left = diagonal[..., size:, :size]  # Cc
        inverse_a, inverse_b = inverse[..., 0::2, :, :], inverse[..., 1::2, :, :]
        low = -torch.matmul(inverse_b, torch.matmul(lower_left, inverse_a))
        inverse = torch.cat(
            [
                torch.cat([inverse_a, torch.zeros_like(inverse_a)], dim=-1),
                torch.cat([low, inverse_b], dim=-1),
            ],
            dim=-2,
        )
        size *= 2
    return torch.matmul(inverse[..., 0, :, :], rhs)


_SOLVE_FNS = {
    "blocked_inverse": _solve_blocked_inverse,
    "forward_substitution": _solve_forward_substitution,
}


def _affine_coefficients(
    k_tilde: torch.Tensor,
    u_hat: torch.Tensor,
    r_prime: torch.Tensor,
    chunk_decay: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Coefficients of the chunk-to-chunk recurrence ``Sk_C = (exp(b_C) I - K_tilde^T U_hat) Sk + K_tilde^T R'``.

    Neither coefficient contains ``Sk``, so all chunks are computed at once.
    """
    identity = torch.eye(k_tilde.shape[-2], dtype=k_tilde.dtype, device=k_tilde.device)
    return chunk_decay * identity - torch.matmul(k_tilde, u_hat), torch.matmul(k_tilde, r_prime)


def _compose_affine(
    a_left: torch.Tensor,
    b_left: torch.Tensor,
    a_right: torch.Tensor,
    b_right: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compose two affine maps, left first: ``(A_r A_l, A_r B_l + B_r)``; associative, so the scan is valid."""
    return torch.matmul(a_right, a_left), torch.matmul(a_right, b_left) + b_right


def _scan_serial(
    lhs: torch.Tensor,
    forced: torch.Tensor,
    k_tilde: torch.Tensor,
    r_prime: torch.Tensor,
    u_hat: torch.Tensor,
    chunk_decay: torch.Tensor,
    state: torch.Tensor,
    chunks: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Walk the chunks one at a time; the output is appended before the update, which is the exclusive prefix."""
    outputs = []
    for n in range(chunks):
        outputs.append(torch.matmul(lhs[:, :, n], state) + forced[:, :, n])
        state = chunk_decay[:, :, n] * state + torch.matmul(
            k_tilde[:, :, n], r_prime[:, :, n] - torch.matmul(u_hat[:, :, n], state)
        )
    return torch.stack(outputs, dim=2), state


def _scan_hoisted(
    lhs: torch.Tensor,
    forced: torch.Tensor,
    k_tilde: torch.Tensor,
    r_prime: torch.Tensor,
    u_hat: torch.Tensor,
    chunk_decay: torch.Tensor,
    state: torch.Tensor,
    chunks: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """As :func:`_scan_serial`, with the affine coefficients and the output matmul hoisted out of the loop."""
    a_matrix, b_matrix = _affine_coefficients(k_tilde, u_hat, r_prime, chunk_decay)
    entering_states = []
    for n in range(chunks):
        entering_states.append(state)  # exclusive prefix: the state before the update that follows
        state = torch.matmul(a_matrix[:, :, n], state) + b_matrix[:, :, n]
    entering = torch.stack(entering_states, dim=2)
    return torch.matmul(lhs, entering) + forced, state


def _scan_assoc(
    lhs: torch.Tensor,
    forced: torch.Tensor,
    k_tilde: torch.Tensor,
    r_prime: torch.Tensor,
    u_hat: torch.Tensor,
    chunk_decay: torch.Tensor,
    state: torch.Tensor,
    chunks: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Hillis-Steele prefix scan over the affine pairs: no Python loop over chunks.

    Round ``d`` composes the pair at ``n - d`` into the pair at ``n >= d``; the slice form needs no identity
    padding and works for any number of chunks. The exclusive prefix is formed by prepending the incoming state.
    """
    a_matrix, b_matrix = _affine_coefficients(k_tilde, u_hat, r_prime, chunk_decay)

    distance = 1
    while distance < chunks:
        a_new, b_new = _compose_affine(
            a_matrix[:, :, : chunks - distance],
            b_matrix[:, :, : chunks - distance],
            a_matrix[:, :, distance:],
            b_matrix[:, :, distance:],
        )
        a_matrix = torch.cat([a_matrix[:, :, :distance], a_new], dim=2)
        b_matrix = torch.cat([b_matrix[:, :, :distance], b_new], dim=2)
        distance *= 2

    incoming = state.unsqueeze(2)
    if chunks == 1:
        entering = incoming  # a single chunk's exclusive prefix is the incoming state
    else:
        rest = torch.matmul(a_matrix[:, :, : chunks - 1], incoming) + b_matrix[:, :, : chunks - 1]
        entering = torch.cat([incoming, rest], dim=2)
    final_state = torch.matmul(a_matrix[:, :, chunks - 1], state) + b_matrix[:, :, chunks - 1]
    return torch.matmul(lhs, entering) + forced, final_state


_SCAN_FNS = {
    "serial": _scan_serial,
    "hoisted": _scan_hoisted,
    "assoc": _scan_assoc,
}


def chunked_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    solver: str = "blocked_inverse",
    scan: str = "hoisted",
    compute_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """The gated delta rule in the blocked form, mathematically identical to :func:`naive_gated_delta_rule`.

    Within a chunk the ``chunk_size`` rank-one updates collapse into one unit lower triangular solve and a few
    matmuls, issued for every chunk at once; only the chunk-to-chunk state is sequential. Returns the same
    ``(output, final_state)`` as :func:`naive_gated_delta_rule`.

    Args:
        query, key, value, g, beta: As :func:`naive_gated_delta_rule`.
        chunk_size (int, optional): Tokens per chunk; the sequence is zero-padded up to a multiple. A power of two
            keeps ``solver="blocked_inverse"`` available. Defaults to 64, the layer's value.
        scale (Optional[float], optional): Query multiplier. Defaults to ``head_dim_qk**-0.5``.
        initial_state (Optional[torch.Tensor], optional): ``[batch, heads, head_dim_qk, head_dim_v]``, else zeros.
        output_final_state (bool, optional): Also return the state after the last token. Defaults to False.
        solver (str, optional): In-chunk triangular solver, one of :data:`SOLVERS`. ``"blocked_inverse"`` falls back
            to ``"forward_substitution"`` with a warning for a non-power-of-two ``chunk_size``. Defaults to the former.
        scan (str, optional): Chunk-to-chunk scan, one of :data:`SCANS`; same recurrence, trading sequential steps
            against memory. Defaults to ``"hoisted"``.
        compute_dtype (Optional[torch.dtype], optional): Dtype the computation runs in, result cast back to
            ``query.dtype``. Defaults to None, i.e. ``query.dtype`` throughout.
    """
    _validate_inputs(query, key, value, g, beta, initial_state, compute_dtype)
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}.")
    if scan not in SCANS:
        raise ValueError(f"scan must be one of {SCANS}, got {scan!r}.")
    chunk = int(chunk_size)
    if chunk < 1:
        raise ValueError(f"chunk_size must be at least 1, got {chunk_size!r}.")

    batch, sequence, heads, head_dim_qk = query.shape
    head_dim_v = value.shape[-1]
    if scale is None:
        scale = head_dim_qk**-0.5

    if solver == "blocked_inverse" and chunk & (chunk - 1):
        # Warn rather than fall back silently or raise: the two solvers compute the same thing.
        warnings.warn(
            f"chunked_gated_delta_rule(solver='blocked_inverse') needs a power-of-two chunk_size and got "
            f"{chunk}; falling back to solver='forward_substitution', which is the same math with {chunk} "
            f"sequential steps per chunk instead of log2(chunk_size) batched rounds.",
            stacklevel=2,
        )
        solver = "forward_substitution"

    # One precision recipe, identical to naive_gated_delta_rule's so the two can be one comparison's two legs.
    input_dtype = query.dtype
    compute = input_dtype if compute_dtype is None else compute_dtype

    # [batch, sequence, heads, head_dim] -> [batch, heads, sequence, head_dim]; scale multiplies query only.
    q = query.to(compute).transpose(1, 2) * scale
    k = key.to(compute).transpose(1, 2)
    v = value.to(compute).transpose(1, 2)
    log_decay = g.to(compute).transpose(1, 2)
    strength = beta.to(compute).transpose(1, 2)
    if initial_state is None:
        state = torch.zeros(batch, heads, head_dim_qk, head_dim_v, dtype=compute, device=query.device)
    else:
        state = initial_state.to(compute)

    padding = (-sequence) % chunk
    if padding:
        # Zero padding needs no special case: q=k=v=0, beta=0, g=0 means the padded rows neither write to nor decay
        # the state, their outputs are zero and sliced off below, and b_C keeps the last real token's value.
        q = F.pad(q, (0, 0, 0, padding))
        k = F.pad(k, (0, 0, 0, padding))
        v = F.pad(v, (0, 0, 0, padding))
        log_decay = F.pad(log_decay, (0, padding))
        strength = F.pad(strength, (0, padding))
    chunks = (sequence + padding) // chunk

    q = q.reshape(batch, heads, chunks, chunk, head_dim_qk)
    k = k.reshape(batch, heads, chunks, chunk, head_dim_qk)
    v = v.reshape(batch, heads, chunks, chunk, head_dim_v)
    log_decay = log_decay.reshape(batch, heads, chunks, chunk)
    strength = strength.reshape(batch, heads, chunks, chunk)

    # In-chunk quantities for every chunk at once; `cumulative` is b_i, so every exponential below has a g <= 0.
    cumulative = log_decay.cumsum(dim=-1)
    decay_i = cumulative.exp().unsqueeze(-1)  # exp(b_i)
    decay_strict = _decay_matrix(cumulative, inclusive=False)  # exp(b_i - b_m), i > m
    decay_inclusive = _decay_matrix(cumulative, inclusive=True)  # exp(b_i - b_m), i >= m
    decay_tail = (cumulative[..., -1:] - cumulative).exp().unsqueeze(-1)  # exp(b_C - b_m)
    chunk_decay = cumulative[..., -1].exp()[..., None, None]  # exp(b_C)

    beta_column = strength.unsqueeze(-1)
    k_transposed = k.transpose(-1, -2)

    # (I + diag(beta) L') U_hat = diag(beta) K_hat and (I + diag(beta) L') R' = diag(beta) V, solved together.
    strict_lower = beta_column * (torch.matmul(k, k_transposed) * decay_strict)
    k_hat = decay_i * k
    rhs = torch.cat([beta_column * k_hat, beta_column * v], dim=-1)
    solution = _SOLVE_FNS[solver](strict_lower, rhs)
    u_hat, r_prime = solution[..., :head_dim_qk], solution[..., head_dim_qk:]

    a_prime = torch.matmul(q, k_transposed) * decay_inclusive  # A'_{i,m}
    q_hat = decay_i * q
    lhs = q_hat - torch.matmul(a_prime, u_hat)  # Q_hat - A' U_hat
    forced = torch.matmul(a_prime, r_prime)  # A' R'
    k_tilde = (decay_tail * k).transpose(-1, -2)  # K_tilde^T

    chunk_outputs, final_state = _SCAN_FNS[scan](lhs, forced, k_tilde, r_prime, u_hat, chunk_decay, state, chunks)

    out = chunk_outputs.reshape(batch, heads, chunks * chunk, head_dim_v)
    out = out[:, :, :sequence].transpose(1, 2).to(input_dtype)
    return out, (final_state.to(input_dtype) if output_final_state else None)
