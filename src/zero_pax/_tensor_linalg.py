"""Linear algebra, einsum, convolution, and patch operations routed via ml_switcheroo_compiler.ops."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import ml_switcheroo_compiler.ops as _cops
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import ensure_tensor
from ml_switcheroo_compiler.ops.configs import ConvConfig
from ml_switcheroo_compiler.ops.distributed_ops import broadcast_to as _compiler_broadcast_to

from zero_pax._errors import (
    EinsumEquationDomainFault,
    ShapeBroadcastDomainFault,
    raise_pax_domain_error,
)
from zero_pax._tensor_core import (
    Tensor,
    TensorOrScalar,
    _broadcast_shapes,
    _cast_compiler_tensor,
    _emit_canonical_node,
    _int_max,
    _is_traced_call,
    _promote_dtypes,
    _shape_size,
    _to_compiler_dtype,
    asarray,
    reshape,
    transpose,
)


def _validate_matmul_operands(ta: Tensor, tb: Tensor) -> None:
    """Validate matrix multiplication dimensions across 1D, 2D, and batched N-D tensors.

    Args:
        ta: Left-hand `Tensor`.
        tb: Right-hand `Tensor`.
    """
    if ta.ndim == 1 and tb.ndim == 1:
        if ta.shape[0] != tb.shape[0]:
            raise_pax_domain_error(
                ShapeBroadcastDomainFault(
                    lhs_shape=ta.shape,
                    rhs_shape=tb.shape,
                    operation="matmul",
                    detail=f"Inner dimensions do not match for 1D dot: {ta.shape} vs {tb.shape}",
                )
            )
        return
    if tb.ndim == 1:
        if tb.shape[0] != ta.shape[-1]:
            raise_pax_domain_error(
                ShapeBroadcastDomainFault(
                    lhs_shape=ta.shape,
                    rhs_shape=tb.shape,
                    operation="matmul",
                    detail=f"Shape mismatch in matmul: {ta.shape} @ {tb.shape}",
                )
            )
        return
    if ta.ndim == 1:
        if tb.shape[-2] != ta.shape[0]:
            raise_pax_domain_error(
                ShapeBroadcastDomainFault(
                    lhs_shape=ta.shape,
                    rhs_shape=tb.shape,
                    operation="matmul",
                    detail=f"Shape mismatch in matmul: {ta.shape} @ {tb.shape}",
                )
            )
        return
    if ta.shape[-1] != tb.shape[-2]:
        raise_pax_domain_error(
            ShapeBroadcastDomainFault(
                lhs_shape=ta.shape,
                rhs_shape=tb.shape,
                operation="matmul",
                detail=f"Contraction dimension mismatch in matmul: {ta.shape} vs {tb.shape}",
            )
        )
    _ = _broadcast_shapes(ta.shape[:-2], tb.shape[:-2])


def _infer_matmul_output_shape(ta: Tensor, tb: Tensor) -> tuple[int, ...]:
    """Compute the exact output shape of `ta @ tb` across 1D, 2D, and batched N-D tensors.

    Args:
        ta: Validated left-hand `Tensor`.
        tb: Validated right-hand `Tensor`.

    Returns:
        Output shape tuple.
    """
    if ta.ndim == 1 and tb.ndim == 1:
        return ()
    if tb.ndim == 1:
        return ta.shape[:-1]
    if ta.ndim == 1:
        return tb.shape[:-2] + (tb.shape[-1],)
    batch_shape = _broadcast_shapes(ta.shape[:-2], tb.shape[:-2])
    return batch_shape + (ta.shape[-2], tb.shape[-1])


def matmul(a: TensorOrScalar, b: TensorOrScalar) -> Tensor:
    """Compute matrix product of two tensors via `ml_switcheroo_compiler.ops.matmul` / canonical `MatMul`.

    Args:
        a: Left-hand tensor operand.
        b: Right-hand tensor operand.

    Returns:
        Matrix product `Tensor`.
    """
    ta = asarray(a)
    tb = asarray(b)
    _validate_matmul_operands(ta, tb)
    out_dt = _promote_dtypes(ta.dtype, tb.dtype)
    ct_a = _cast_compiler_tensor(ta._compiler_tensor, out_dt)
    ct_b = _cast_compiler_tensor(tb._compiler_tensor, out_dt)
    if not _is_traced_call(ct_a, ct_b):
        ct = ensure_tensor(_cops.matmul(ct_a, ct_b))
        return Tensor.from_compiler_tensor(ct, dtype=out_dt)
    out_shape = _infer_matmul_output_shape(ta, tb)
    ct = _emit_canonical_node("MatMul", [ct_a, ct_b], {}, out_shape, _to_compiler_dtype(out_dt))
    return Tensor.from_compiler_tensor(ct, dtype=out_dt)


def dot(a: TensorOrScalar, b: TensorOrScalar) -> Tensor:
    """Compute dot product of two tensors via `ml_switcheroo_compiler.ops.dot` / `matmul`.

    Args:
        a: First input tensor.
        b: Second input tensor.

    Returns:
        Dot product `Tensor`.
    """
    ta = asarray(a)
    tb = asarray(b)
    _validate_matmul_operands(ta, tb)
    out_dt = _promote_dtypes(ta.dtype, tb.dtype)
    ct_a = _cast_compiler_tensor(ta._compiler_tensor, out_dt)
    ct_b = _cast_compiler_tensor(tb._compiler_tensor, out_dt)
    if ta.ndim <= 2 and tb.ndim <= 2:
        ct = ensure_tensor(_cops.dot(ct_a, ct_b))
        return Tensor.from_compiler_tensor(ct, dtype=out_dt)
    ct = ensure_tensor(_cops.matmul(ct_a, ct_b))
    return Tensor.from_compiler_tensor(ct, dtype=out_dt)


def _expand_ellipsis(spec: str, ndim: int, ellipsis_labels: str) -> str:
    """Replace `'...'` in an einsum subscript `spec` with `ellipsis_labels`.

    Args:
        spec: Single operand or output subscript string.
        ndim: Rank of the corresponding operand (used when `spec` contains `'...'`).
        ellipsis_labels: Assigned label characters for broadcast ellipsis axes.

    Returns:
        Subscript string with `'...'` replaced by concrete axis labels.
    """
    clean = spec.replace(" ", "")
    if "..." not in clean:
        return clean
    explicit_count = len(clean) - 3
    ell_count = _int_max(0, ndim - explicit_count)
    sub_labels = ellipsis_labels[len(ellipsis_labels) - ell_count :] if ell_count > 0 else ""
    return clean.replace("...", sub_labels)


def _allocate_ellipsis_labels(equation: str, count: int) -> str:
    """Allocate `count` subscript characters not already present in `equation`.

    Args:
        equation: Raw einsum subscript equation string.
        count: Number of ellipsis broadcast dimensions to label.

    Returns:
        String of `count` unique label characters disjoint from `equation`.
    """
    used: set[str] = set()
    for ch in equation:
        if ch.isalpha():
            used.add(ch)
    pool = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    selected: list[str] = []
    for ch in pool:
        if ch not in used:
            selected.append(ch)
            if len(selected) == count:
                break
    return "".join(selected)


def _deduplicate_operand_axes(
    tensor: Tensor,
    spec: str,
    needed_chars: set[str],
) -> tuple[Tensor, str]:
    """Extract repeated diagonal axes and sum out unreferenced axes on a single einsum operand.

    Args:
        tensor: Input `Tensor` operand.
        spec: Subscript string of length `tensor.ndim`.
        needed_chars: Characters referenced by other operands or the final output specification.

    Returns:
        Pair `(reduced_tensor, unique_needed_spec)` where all characters in `unique_needed_spec` are distinct.
    """
    from zero_pax._tensor_ops import eye
    from zero_pax._tensor_reductions import sum as reduce_sum

    cur_t = tensor
    cur_sp = spec
    while len(set(cur_sp)) < len(cur_sp):
        idx = 0
        while cur_sp.index(cur_sp[idx]) == idx:
            idx += 1
        second_pos = idx
        dup_char = cur_sp[second_pos]
        first_pos = cur_sp.index(dup_char)
        other_axes = [ax for ax in range(len(cur_sp)) if ax not in (first_pos, second_pos)]
        perm = (*other_axes, first_pos, second_pos)
        cur_t = transpose(cur_t, perm)
        dim_d = cur_t.shape[-1]
        diag_mask = eye(dim_d, dim_d, dtype=cur_t.dtype)
        bcast_shape = (1,) * len(other_axes) + (dim_d, dim_d)
        cur_t = reduce_sum(cur_t * reshape(diag_mask, bcast_shape), axis=-1)
        cur_sp = "".join(cur_sp[ax] for ax in other_axes) + dup_char

    drop_axes = [idx for idx, ch in enumerate(cur_sp) if ch not in needed_chars]
    if drop_axes:
        cur_t = reduce_sum(cur_t, axis=drop_axes)
        cur_sp = "".join(ch for idx, ch in enumerate(cur_sp) if idx not in drop_axes)
    return cur_t, cur_sp


def _contract_binary_canonical(
    lhs: Tensor,
    sp_a: str,
    rhs: Tensor,
    sp_b: str,
    keep_chars: set[str],
    dim_sizes: Mapping[str, int],
) -> tuple[Tensor, str]:
    """Contract two deduplicated operands via canonical `Transpose`, `Reshape`, and `MatMul`.

    Args:
        lhs: Left operand `Tensor` with unique subscript labels `sp_a`.
        sp_a: Deduplicated subscript string for `lhs`.
        rhs: Right operand `Tensor` with unique subscript labels `sp_b`.
        sp_b: Deduplicated subscript string for `rhs`.
        keep_chars: Subscript characters that must survive after contracting `(lhs, rhs)`.
        dim_sizes: Mapping from subscript label to concrete dimension length.

    Returns:
        Pair `(contracted_tensor, contracted_spec)`.
    """
    batch_chars = [ch for ch in sp_a if ch in sp_b and ch in keep_chars]
    contract_chars = [ch for ch in sp_a if ch in sp_b and ch not in keep_chars]
    free_a = [ch for ch in sp_a if ch not in sp_b and ch in keep_chars]
    free_b = [ch for ch in sp_b if ch not in sp_a and ch in keep_chars]

    order_a = batch_chars + free_a + contract_chars
    if "".join(order_a) != sp_a:
        perm_a = tuple(sp_a.index(ch) for ch in order_a)
        lhs = transpose(lhs, perm_a)

    order_b = batch_chars + contract_chars + free_b
    if "".join(order_b) != sp_b:
        perm_b = tuple(sp_b.index(ch) for ch in order_b)
        rhs = transpose(rhs, perm_b)

    batch_shape = tuple(dim_sizes[ch] for ch in batch_chars)
    free_a_shape = tuple(dim_sizes[ch] for ch in free_a)
    free_b_shape = tuple(dim_sizes[ch] for ch in free_b)
    contract_shape = tuple(dim_sizes[ch] for ch in contract_chars)

    m_dim = _shape_size(free_a_shape)
    k_dim = _shape_size(contract_shape)
    n_dim = _shape_size(free_b_shape)

    lhs_mat = reshape(lhs, (*batch_shape, m_dim, k_dim))
    rhs_mat = reshape(rhs, (*batch_shape, k_dim, n_dim))
    prod_mat = matmul(lhs_mat, rhs_mat)

    out_sp = "".join(batch_chars + free_a + free_b)
    out_shape = (*batch_shape, *free_a_shape, *free_b_shape)
    return reshape(prod_mat, out_shape), out_sp


def _lower_einsum_canonical(
    tensors: Sequence[Tensor],
    in_specs: Sequence[str],
    out_spec: str,
    dim_sizes: Mapping[str, int],
) -> Tensor:
    """Lower arbitrary Einstein summation into canonical `Transpose`, `Reshape`, `ReduceSum`, and `MatMul` ops.

    Args:
        tensors: Dtype-aligned and broadcast-aligned input `Tensor` operands.
        in_specs: Expanded input subscript strings matching `tensors`.
        out_spec: Expanded output subscript string.
        dim_sizes: Mapping from subscript label to concrete dimension length.

    Returns:
        Contracted output `Tensor` composed strictly of canonical schema-verified IR nodes.
    """
    other_union = set(out_spec)
    for sp in in_specs[1:]:
        other_union.update(sp)
    cur_t, cur_sp = _deduplicate_operand_axes(tensors[0], in_specs[0], other_union)

    for idx in range(1, len(tensors)):
        rem_chars = set(out_spec)
        for sp in in_specs[idx + 1 :]:
            rem_chars.update(sp)
        rhs_needed = set(cur_sp) | rem_chars
        rhs_t, rhs_sp = _deduplicate_operand_axes(tensors[idx], in_specs[idx], rhs_needed)
        cur_t, cur_sp = _contract_binary_canonical(
            cur_t,
            cur_sp,
            rhs_t,
            rhs_sp,
            rem_chars,
            dim_sizes,
        )

    if cur_sp != out_spec:
        final_perm = tuple(cur_sp.index(ch) for ch in out_spec)
        cur_t = transpose(cur_t, final_perm)
    return cur_t


def einsum(equation: str, *operands: TensorOrScalar) -> Tensor:
    """Evaluate Einstein summation via `ml_switcheroo_compiler.ops.einsum`.

    Supports explicit and implicit subscript equations, repeated diagonal/trace
    subscripts (e.g. `'ii->'`, `'ii->i'`), singleton broadcast dimensions, and `'...'`
    ellipsis batch dimensions even when uppercase letters appear in `equation`.

    Args:
        equation: Einsum subscript specification string.
        *operands: Input tensors for the contraction.

    Returns:
        Contracted output `Tensor`.
    """
    tensors = [asarray(op) for op in operands]
    op_shapes = tuple(t.shape for t in tensors)
    if "->" in equation:
        lhs, rhs = equation.split("->", 1)
    else:
        lhs = equation
        rhs = None

    raw_in_specs = [s.strip() for s in lhs.split(",")]
    if len(raw_in_specs) != len(tensors):
        raise_pax_domain_error(
            EinsumEquationDomainFault(
                equation=equation,
                operand_shapes=op_shapes,
                detail=(
                    f"Number of einsum subscripts ({len(raw_in_specs)}) does not match operands ({len(tensors)})"
                ),
            )
        )

    max_ell_rank = 0
    for spec, t in zip(raw_in_specs, tensors, strict=True):
        clean = spec.replace(" ", "")
        if "..." in clean:
            max_ell_rank = _int_max(max_ell_rank, t.ndim - (len(clean) - 3))

    ell_labels = _allocate_ellipsis_labels(equation, max_ell_rank)
    in_specs = [
        _expand_ellipsis(spec, t.ndim, ell_labels)
        for spec, t in zip(raw_in_specs, tensors, strict=True)
    ]

    if rhs is not None:
        out_spec = rhs.replace(" ", "").replace("...", ell_labels)
    else:
        counts: dict[str, int] = {}
        for sp in in_specs:
            for ch in sp:
                counts[ch] = counts.get(ch, 0) + 1
        single_chars: list[str] = []
        for ch, cnt in counts.items():
            if cnt == 1:
                single_chars.append(ch)
        out_spec = "".join(sorted(single_chars))

    dim_sizes: dict[str, int] = {}
    for sp, t in zip(in_specs, tensors, strict=True):
        if len(sp) != t.ndim:
            raise_pax_domain_error(
                EinsumEquationDomainFault(
                    equation=equation,
                    operand_shapes=op_shapes,
                    detail=f"Einsum subscript {sp!r} does not match operand shape {t.shape}",
                )
            )
        for ch, d in zip(sp, t.shape, strict=True):
            if ch in dim_sizes and dim_sizes[ch] != d:
                if dim_sizes[ch] == 1:
                    dim_sizes[ch] = d
                elif d != 1:
                    raise_pax_domain_error(
                        EinsumEquationDomainFault(
                            equation=equation,
                            operand_shapes=op_shapes,
                            detail=(
                                f"Dimension size mismatch for axis {ch!r}: {dim_sizes[ch]} vs {d}"
                            ),
                        )
                    )
            else:
                dim_sizes[ch] = d

    out_dtype = tensors[0].dtype
    for t in tensors[1:]:
        out_dtype = _promote_dtypes(out_dtype, t.dtype)

    prepared_cts: list[CompilerTensor] = []
    prepared_tensors: list[Tensor] = []
    for sp, t in zip(in_specs, tensors, strict=True):
        cast_ct = _cast_compiler_tensor(t._compiler_tensor, out_dtype)
        expected_shape = tuple(dim_sizes[ch] for ch in sp)
        if t.shape != expected_shape:
            if not _is_traced_call(cast_ct):
                cast_ct = ensure_tensor(_compiler_broadcast_to(cast_ct, expected_shape))
            else:
                cast_ct = _emit_canonical_node(
                    "BroadcastTo",
                    [cast_ct],
                    {"shape": list(expected_shape)},
                    expected_shape,
                    cast_ct.dtype,
                )
        prepared_cts.append(cast_ct)
        prepared_tensors.append(Tensor.from_compiler_tensor(cast_ct, dtype=out_dtype))

    if _is_traced_call(*prepared_cts):
        return _lower_einsum_canonical(prepared_tensors, in_specs, out_spec, dim_sizes)

    expanded_eq = f"{','.join(in_specs)}->{out_spec}"
    ct = ensure_tensor(_cops.einsum(expanded_eq, *prepared_cts))
    return Tensor.from_compiler_tensor(ct, dtype=out_dtype)


def _lower_conv2d_canonical(
    t_lhs: Tensor,
    t_rhs: Tensor,
    strides_pair: tuple[int, int],
    pad_cfg: str | list[tuple[int, int]],
    lhs_dil_pair: tuple[int, int],
    rhs_dil_pair: tuple[int, int],
    dimension_numbers: tuple[str, str, str],
    groups: int,
) -> Tensor:
    """Lower traced 2D `conv_general_dilated` into canonical 2D `MatMul`, `Slice`, `Reshape`, and `Concatenate`.

    Reshaping im2col patches to 2D `(B * H_out * W_out, K)` prior to `MatMul` ensures reverse-mode
    autodiff (`grad_proven` and `zero_jax.value_and_grad`) differentiates strictly 2D matrix products.

    Args:
        t_lhs: Dtype-aligned 4D activation `Tensor`.
        t_rhs: Dtype-aligned 4D kernel `Tensor`.
        strides_pair: Spatial strides `(sh, sw)`.
        pad_cfg: `'SAME'`, `'VALID'`, or `[(pad_top, pad_bottom), (pad_left, pad_right)]`.
        lhs_dil_pair: Input spatial dilation `(lh, lw)`.
        rhs_dil_pair: Kernel spatial dilation `(dh, dw)`.
        dimension_numbers: Layout triple `(lhs_spec, rhs_spec, out_spec)`.
        groups: Feature group count (`>= 1`).

    Returns:
        Convolved 4D `Tensor` matching `out_spec`.
    """
    from zero_pax._tensor_ops import concatenate, zeros

    lhs_spec, rhs_spec, out_spec = dimension_numbers
    lhs_perm = (
        lhs_spec.index("N"),
        lhs_spec.index("H"),
        lhs_spec.index("W"),
        lhs_spec.index("C"),
    )
    x_nhwc = t_lhs if lhs_perm == (0, 1, 2, 3) else transpose(t_lhs, lhs_perm)
    rhs_perm = (
        rhs_spec.index("H"),
        rhs_spec.index("W"),
        rhs_spec.index("I"),
        rhs_spec.index("O"),
    )
    w_hwio = t_rhs if rhs_perm == (0, 1, 2, 3) else transpose(t_rhs, rhs_perm)

    lh, lw = lhs_dil_pair
    if lh > 1 and x_nhwc.shape[1] > 1:
        b_s, in_h, cur_w, c_s = x_nhwc.shape
        gap_h = zeros((b_s, lh - 1, cur_w, c_s), dtype=x_nhwc.dtype)
        h_parts: list[Tensor] = []
        for idx in range(in_h):
            h_parts.append(x_nhwc[:, idx : idx + 1, :, :])
            if idx + 1 < in_h:
                h_parts.append(gap_h)
        x_nhwc = concatenate(h_parts, axis=1)

    if lw > 1 and x_nhwc.shape[2] > 1:
        b_s, cur_h, in_w, c_s = x_nhwc.shape
        gap_w = zeros((b_s, cur_h, lw - 1, c_s), dtype=x_nhwc.dtype)
        w_parts: list[Tensor] = []
        for idx in range(in_w):
            w_parts.append(x_nhwc[:, :, idx : idx + 1, :])
            if idx + 1 < in_w:
                w_parts.append(gap_w)
        x_nhwc = concatenate(w_parts, axis=2)

    b_sz, cur_h, cur_w, c_in = x_nhwc.shape
    fh, fw, c_in_g, c_out = w_hwio.shape
    sh, sw = strides_pair
    dh, dw = rhs_dil_pair
    eff_fh = (fh - 1) * dh + 1
    eff_fw = (fw - 1) * dw + 1

    if isinstance(pad_cfg, str):
        if pad_cfg.upper() == "SAME":
            target_h = (cur_h + sh - 1) // sh
            target_w = (cur_w + sw - 1) // sw
            pad_h = _int_max((target_h - 1) * sh + eff_fh - cur_h, 0)
            pad_w = _int_max((target_w - 1) * sw + eff_fw - cur_w, 0)
            pad_top, pad_bottom = pad_h // 2, pad_h - pad_h // 2
            pad_left, pad_right = pad_w // 2, pad_w - pad_w // 2
        else:
            pad_top = pad_bottom = pad_left = pad_right = 0
    else:
        pad_top, pad_bottom = pad_cfg[0]
        pad_left, pad_right = pad_cfg[1]

    x_pad = x_nhwc
    if pad_top > 0 or pad_bottom > 0:
        row_slabs: list[Tensor] = []
        if pad_top > 0:
            row_slabs.append(zeros((b_sz, pad_top, cur_w, c_in), dtype=x_pad.dtype))
        row_slabs.append(x_pad)
        if pad_bottom > 0:
            row_slabs.append(zeros((b_sz, pad_bottom, cur_w, c_in), dtype=x_pad.dtype))
        x_pad = concatenate(row_slabs, axis=1)

    padded_h = x_pad.shape[1]
    if pad_left > 0 or pad_right > 0:
        col_slabs: list[Tensor] = []
        if pad_left > 0:
            col_slabs.append(zeros((b_sz, padded_h, pad_left, c_in), dtype=x_pad.dtype))
        col_slabs.append(x_pad)
        if pad_right > 0:
            col_slabs.append(zeros((b_sz, padded_h, pad_right, c_in), dtype=x_pad.dtype))
        x_pad = concatenate(col_slabs, axis=2)

    padded_w = x_pad.shape[2]
    out_h = _int_max(0, (padded_h - eff_fh) // sh + 1)
    out_w = _int_max(0, (padded_w - eff_fw) // sw + 1)
    eff_groups = _int_max(1, groups)
    c_out_g = c_out // eff_groups

    group_outs: list[Tensor] = []
    for g in range(eff_groups):
        sub_x = x_pad if eff_groups == 1 else x_pad[:, :, :, g * c_in_g : (g + 1) * c_in_g]
        sub_w = w_hwio if eff_groups == 1 else w_hwio[:, :, :, g * c_out_g : (g + 1) * c_out_g]
        taps: list[Tensor] = []
        for i in range(fh):
            h_lo = i * dh
            h_hi = h_lo + out_h * sh
            for j in range(fw):
                w_lo = j * dw
                w_hi = w_lo + out_w * sw
                taps.append(sub_x[:, h_lo:h_hi:sh, w_lo:w_hi:sw, :])
        patches = taps[0] if len(taps) == 1 else concatenate(taps, axis=3)
        k_flat = fh * fw * c_in_g
        patches_2d = reshape(patches, (b_sz * out_h * out_w, k_flat))
        w_2d = reshape(sub_w, (k_flat, c_out_g))
        group_outs.append(reshape(matmul(patches_2d, w_2d), (b_sz, out_h, out_w, c_out_g)))

    out_nhwc = group_outs[0] if len(group_outs) == 1 else concatenate(group_outs, axis=3)
    out_perm = tuple("NHWC".index(ch) for ch in out_spec)
    return out_nhwc if out_perm == (0, 1, 2, 3) else transpose(out_nhwc, out_perm)


def conv_general_dilated(
    lhs: TensorOrScalar,
    rhs: TensorOrScalar,
    window_strides: tuple[int, int] = (1, 1),
    padding: str | Sequence[tuple[int, int]] = "SAME",
    lhs_dilation: tuple[int, int] = (1, 1),
    rhs_dilation: tuple[int, int] = (1, 1),
    dimension_numbers: tuple[str, str, str] = ("NHWC", "HWIO", "NHWC"),
    feature_group_count: int = 1,
) -> Tensor:
    """Execute 2D general dilated convolution via `ml_switcheroo_compiler.ops.conv_general_dilated`.

    Args:
        lhs: 4D input activation tensor (default `NHWC`).
        rhs: 4D convolution kernel tensor (default `HWIO`).
        window_strides: 2D spatial strides `(stride_h, stride_w)`.
        padding: `'SAME'`, `'VALID'`, or explicit `[(pad_top, pad_bottom), (pad_left, pad_right)]`.
        lhs_dilation: 2D input dilation `(lh, lw)`.
        rhs_dilation: 2D kernel dilation `(dh, dw)`.
        dimension_numbers: Layout triple `(lhs_spec, rhs_spec, out_spec)`.
        feature_group_count: Number of channel groups (`>= 1`).

    Returns:
        Convolved 4D `Tensor`.
    """
    t_lhs = asarray(lhs)
    t_rhs = asarray(rhs)
    out_dt = _promote_dtypes(t_lhs.dtype, t_rhs.dtype)
    ct_lhs = _cast_compiler_tensor(t_lhs._compiler_tensor, out_dt)
    ct_rhs = _cast_compiler_tensor(t_rhs._compiler_tensor, out_dt)
    pad_cfg: str | list[tuple[int, int]] = (
        padding if isinstance(padding, str) else [(int(b), int(a)) for b, a in padding]
    )
    strides_pair = (int(window_strides[0]), int(window_strides[1]))
    lhs_dil_pair = (int(lhs_dilation[0]), int(lhs_dilation[1]))
    rhs_dil_pair = (int(rhs_dilation[0]), int(rhs_dilation[1]))
    groups_int = int(feature_group_count)
    if _is_traced_call(ct_lhs, ct_rhs):
        return _lower_conv2d_canonical(
            Tensor.from_compiler_tensor(ct_lhs, dtype=out_dt),
            Tensor.from_compiler_tensor(ct_rhs, dtype=out_dt),
            strides_pair,
            pad_cfg,
            lhs_dil_pair,
            rhs_dil_pair,
            dimension_numbers,
            groups_int,
        )
    cfg = ConvConfig(
        window_strides=strides_pair,
        padding=pad_cfg,
        lhs_dilation=lhs_dil_pair,
        rhs_dilation=rhs_dil_pair,
        dimension_numbers=dimension_numbers,
        feature_group_count=groups_int,
    )
    ct = ensure_tensor(_cops.conv_general_dilated(ct_lhs, ct_rhs, cfg))
    return Tensor.from_compiler_tensor(ct, dtype=out_dt)


def extract_patches_1d(
    x_pad: TensorOrScalar,
    out_t: int,
    window: int,
    stride: int,
    dilation: int = 1,
) -> Tensor:
    """Extract strided 1D sliding windows from a padded 3D tensor `[B, T_pad, C]` via compiler ops.

    Args:
        x_pad: Padded 3D input tensor of shape `[B, T_pad, C]`.
        out_t: Number of output time steps.
        window: Kernel/window size `K`.
        stride: Temporal stride `S`.
        dilation: Kernel dilation factor `D`.

    Returns:
        4D window tensor of shape `[B, T_out, K, C]`.
    """
    from zero_pax._tensor_ops import concatenate, expand_dims

    t = asarray(x_pad)
    slices: list[Tensor] = []
    for k in range(window):
        start = k * dilation
        end = start + out_t * stride
        window_slice = t[:, start:end:stride, :]
        slices.append(expand_dims(window_slice, axis=2))
    return concatenate(slices, axis=2)


def extract_patches_2d(
    x_pad: TensorOrScalar,
    out_h: int,
    out_w: int,
    window_h: int,
    window_w: int,
    stride_h: int,
    stride_w: int,
    dilation_h: int = 1,
    dilation_w: int = 1,
) -> Tensor:
    """Extract strided 2D sliding windows from a padded 4D tensor `[B, H_pad, W_pad, C]` via compiler ops.

    Args:
        x_pad: Padded 4D input tensor of shape `[B, H_pad, W_pad, C]`.
        out_h: Output spatial height `H_out`.
        out_w: Output spatial width `W_out`.
        window_h: Kernel/window height `K_h`.
        window_w: Kernel/window width `K_w`.
        stride_h: Height stride `S_h`.
        stride_w: Width stride `S_w`.
        dilation_h: Height dilation factor `D_h`.
        dilation_w: Width dilation factor `D_w`.

    Returns:
        6D window tensor of shape `[B, H_out, W_out, K_h, K_w, C]`.
    """
    from zero_pax._tensor_ops import concatenate, expand_dims

    t = asarray(x_pad)
    row_slices: list[Tensor] = []
    for i in range(window_h):
        h_start = i * dilation_h
        h_end = h_start + out_h * stride_h
        col_slices: list[Tensor] = []
        for j in range(window_w):
            w_start = j * dilation_w
            w_end = w_start + out_w * stride_w
            patch = t[:, h_start:h_end:stride_h, w_start:w_end:stride_w, :]
            col_slices.append(expand_dims(expand_dims(patch, axis=3), axis=4))
        row_slices.append(concatenate(col_slices, axis=4))
    return concatenate(row_slices, axis=3)
