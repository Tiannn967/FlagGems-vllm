# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Resident dequantized KV reuse for BW1101 fused online sparse attention."""

from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import _layouts
from triton.experimental.gluon.language.amd.cdna3 import mfma

# Compatibility names requested by the installed HCU public layout reader.
if not hasattr(_layouts, "HCUMFMALayout"):
    _layouts.HCUMFMALayout = _layouts.AMDMFMALayout
if not hasattr(_layouts, "HCUWMMALayout"):
    _layouts.HCUWMMALayout = _layouts.AMDWMMALayout


@g.jit
def resident_values(
    data,
    scale_bytes,
    valid,
    START: gl.constexpr,
    GATHER: gl.constexpr,
    PARENT: gl.constexpr,
):
    d = gl.arange(0, 128, layout=gl.SliceLayout(0, GATHER))
    raw = gl.load(
        data[:, None] + START + d[None, :],
        valid[:, None] & (START + d[None, :] < 448),
        other=0,
    )
    scales = gl.load(
        scale_bytes.to(gl.pointer_type(gl.int64)), valid, other=0x0808080808080808
    )
    e0 = ((scales >> (8 * (START // 64))) & 255).to(gl.int32)
    e1 = ((scales >> (8 * (START // 64 + 1))) & 255).to(gl.int32)
    s0 = (e0 << 23).to(gl.float32, bitcast=True)
    s1 = (e1 << 23).to(gl.float32, bitcast=True)
    scale = gl.where(d[None, :] < 64, s0[:, None], s1[:, None])
    value = (raw.to(gl.float8e4nv, bitcast=True).to(gl.float32) * scale).to(gl.bfloat16)
    if START == 384:
        rope = gl.load(
            (data + 448).to(gl.pointer_type(gl.bfloat16))[:, None] + d[None, :] % 64,
            valid[:, None],
            other=0.0,
        )
        value = gl.where(d[None, :] < 64, value, rope)
    return gl.convert_layout(
        gl.permute(value, (1, 0)), gl.DotOperandLayout(1, PARENT, 4)
    )


@g.jit
def resident_qk(
    q_operand,
    data,
    scale_bytes,
    valid,
    score,
    START: gl.constexpr,
    GATHER: gl.constexpr,
    QPARENT: gl.constexpr,
    VPARENT: gl.constexpr,
):
    k = resident_values(data, scale_bytes, valid, START, GATHER, QPARENT)
    return k, mfma(q_operand, k, score)


@g.jit
def attention_resident(
    q,
    cache,
    stride,
    indices,
    lengths,
    extra_cache,
    extra_stride,
    extra_indices,
    extra_lengths,
    meta,
    prefix,
    partial,
    partial_lse,
    out,
    lse,
    sink,
    scale_log2,
    batch,
    TOPK: gl.constexpr,
    PAGE: gl.constexpr,
    HAS_EXTRA: gl.constexpr,
    EXTRA_TOPK: gl.constexpr,
    EXTRA_PAGE: gl.constexpr,
    HAS_SINK: gl.constexpr,
    BK: gl.constexpr,
    BH: gl.constexpr,
    MAX_SHAPE: gl.constexpr = False,
):
    gl.static_assert(BK == 64 and ((BH == 16) | (BH == 32)))
    wm: gl.constexpr = BH // 16
    qparent: gl.constexpr = _layouts.AMDMFMALayout(3, [16, 16, 16], False, [wm, 4])
    vparent: gl.constexpr = _layouts.AMDMFMALayout(3, [16, 16, 16], False, [4, wm])
    ph: gl.constexpr = gl.SliceLayout(1, qparent)
    vh: gl.constexpr = gl.SliceLayout(0, vparent)
    gather: gl.constexpr = gl.BlockedLayout([1, 16], [8, 8], [4 * wm, 1], [1, 0])
    query_gather: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [wm, 4], [1, 0])
    qh = gl.arange(0, BH, layout=gl.SliceLayout(1, query_gather))
    qd = gl.arange(0, 512, layout=gl.SliceLayout(0, query_gather))
    ng = gl.arange(0, 64, layout=gl.SliceLayout(1, gather))
    h = gl.arange(0, BH, layout=ph)
    vd = gl.arange(0, 128, layout=gl.SliceLayout(1, vparent))
    hv = gl.arange(0, BH, layout=vh)
    part = gl.program_id(1)
    first = gl.load(meta + part * 8)
    if first >= batch:
        return
    begin = gl.load(meta + part * 8 + 1)
    last = gl.load(meta + part * 8 + 2)
    end = gl.load(meta + part * 8 + 3)
    split0 = gl.load(meta + part * 8 + 4)
    base_h = gl.program_id(0) * BH
    for b in range(first, last + 1):
        length = gl.load(lengths + b)
        if MAX_SHAPE:
            main_tiles = gl.cdiv(TOPK, BK)
        else:
            main_tiles = gl.cdiv(gl.maximum(length, 1), BK)
        extra_length = 0
        if HAS_EXTRA:
            extra_length = gl.load(extra_lengths + b)
        if MAX_SHAPE:
            tiles = main_tiles + (gl.cdiv(EXTRA_TOPK, BK) if HAS_EXTRA else 0)
        else:
            tiles = main_tiles + gl.cdiv(gl.maximum(extra_length, 0), BK)
        lo = gl.where(b == first, begin, 0)
        hi = gl.where(b == last, end, tiles)
        ids = indices + b * TOPK
        extra_ids = extra_indices + b * EXTRA_TOPK
        m = gl.full((BH,), float("-inf"), gl.float32, ph)
        den = gl.full((BH,), 0.0, gl.float32, ph)
        a0 = gl.full((128, BH), 0.0, gl.float32, vparent)
        a1 = gl.full((128, BH), 0.0, gl.float32, vparent)
        a2 = gl.full((128, BH), 0.0, gl.float32, vparent)
        a3 = gl.full((128, BH), 0.0, gl.float32, vparent)
        query = gl.load(q + b * 64 * 512 + (base_h + qh[:, None]) * 512 + qd[None, :])
        query_shared = gl.allocate_shared_memory(
            gl.bfloat16, [BH, 512], gl.SwizzledSharedLayout(8, 1, 4, [1, 0])
        )
        query_shared.store(query)
        gl.thread_barrier()
        q0 = query_shared.slice(0, 128, 1).load(gl.DotOperandLayout(0, qparent, 4))
        q1 = query_shared.slice(128, 128, 1).load(gl.DotOperandLayout(0, qparent, 4))
        q2 = query_shared.slice(256, 128, 1).load(gl.DotOperandLayout(0, qparent, 4))
        q3 = query_shared.slice(384, 128, 1).load(gl.DotOperandLayout(0, qparent, 4))
        for t in range(lo, hi):
            main = t < main_tiles
            pos = gl.where(main, t, t - main_tiles) * 64 + ng
            token = gl.load(
                gl.where(main, ids, extra_ids) + pos,
                pos < gl.where(main, TOPK, EXTRA_TOPK),
                other=-1,
            )
            valid = (token >= 0) & (pos < gl.where(main, length, extra_length))
            token = gl.where(valid, token, 0)
            page_size = gl.where(main, 1 << PAGE, 1 << EXTRA_PAGE)
            page = (token >> gl.where(main, PAGE, EXTRA_PAGE)).to(gl.int64)
            slot = token & (page_size - 1)
            row = gl.where(main, cache, extra_cache) + page * gl.where(
                main, stride, extra_stride
            )
            data = row + slot * 576
            scale_bytes = row + page_size * 576 + slot * 8
            score = gl.full((BH, 64), 0.0, gl.float32, qparent)
            k0, score = resident_qk(
                q0,
                data,
                scale_bytes,
                valid,
                score,
                0,
                gather,
                qparent,
                vparent,
            )
            k1, score = resident_qk(
                q1,
                data,
                scale_bytes,
                valid,
                score,
                128,
                gather,
                qparent,
                vparent,
            )
            k2, score = resident_qk(
                q2,
                data,
                scale_bytes,
                valid,
                score,
                256,
                gather,
                qparent,
                vparent,
            )
            k3, score = resident_qk(
                q3,
                data,
                scale_bytes,
                valid,
                score,
                384,
                gather,
                qparent,
                vparent,
            )
            score *= scale_log2
            valid_q = gl.convert_layout(valid, gl.SliceLayout(0, qparent))
            score = gl.where(valid_q[None, :], score, float("-inf"))
            new_m = gl.maximum(m, gl.max(score, 1))
            safe = gl.where(new_m == float("-inf"), 0.0, new_m)
            p = gl.exp2(score - safe[:, None])
            alpha = gl.exp2(m - safe)
            den = den * alpha + gl.sum(p, 1)
            prob = gl.convert_layout(
                gl.permute(p.to(gl.bfloat16), (1, 0)),
                gl.DotOperandLayout(1, vparent, 4),
            )
            av = gl.convert_layout(alpha, vh)
            a0 = mfma(
                gl.convert_layout(k0, gl.DotOperandLayout(0, vparent, 4)),
                prob,
                a0 * av[None, :],
            )
            a1 = mfma(
                gl.convert_layout(k1, gl.DotOperandLayout(0, vparent, 4)),
                prob,
                a1 * av[None, :],
            )
            a2 = mfma(
                gl.convert_layout(k2, gl.DotOperandLayout(0, vparent, 4)),
                prob,
                a2 * av[None, :],
            )
            a3 = mfma(
                gl.convert_layout(k3, gl.DotOperandLayout(0, vparent, 4)),
                prob,
                a3 * av[None, :],
            )
            gl.thread_barrier()
            m = new_m
        factor = gl.where(den != 0, 1.0 / den, 0.0)
        logs = gl.where(den != 0, m + gl.log2(den), float("-inf"))
        natural = gl.where(den > 0, logs * 0.6931471805599453, float("inf"))
        if MAX_SHAPE:
            whole = gl.load(prefix + b + 1) - gl.load(prefix + b) == 1
        else:
            whole = (lo == 0) & (hi == tiles)
        if HAS_SINK:
            s = gl.load(sink + base_h + h)
            gain = gl.where(s == float("inf"), 0.0, 1.0 / (1.0 + gl.exp(s - natural)))
            factor = gl.where(whole, factor * gain, factor)
        fv = gl.convert_layout(factor, vh)
        offset = (base_h + hv[None, :]) * 512 + vd[:, None]
        if whole:
            target_out = out + b * 64 * 512
            gl.store(target_out + offset, (a0 * fv[None, :]).to(gl.bfloat16))
            gl.store(target_out + offset + 128, (a1 * fv[None, :]).to(gl.bfloat16))
            gl.store(target_out + offset + 256, (a2 * fv[None, :]).to(gl.bfloat16))
            gl.store(target_out + offset + 384, (a3 * fv[None, :]).to(gl.bfloat16))
            gl.store(lse + b * 64 + base_h + h, natural)
        else:
            split = gl.load(prefix + b) + gl.where(b == first, split0, 0)
            target_partial = partial + split * 64 * 512
            gl.store(target_partial + offset, a0 * fv[None, :])
            gl.store(target_partial + offset + 128, a1 * fv[None, :])
            gl.store(target_partial + offset + 256, a2 * fv[None, :])
            gl.store(target_partial + offset + 384, a3 * fv[None, :])
            gl.store(partial_lse + split * 64 + base_h + h, logs)
