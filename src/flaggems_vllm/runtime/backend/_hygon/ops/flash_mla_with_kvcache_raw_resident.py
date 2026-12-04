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
def fetch_packed(data, scale_bytes, valid, WORDS: gl.constexpr):
    nlayout: gl.constexpr = gl.SliceLayout(1, WORDS)
    data = gl.convert_layout(data, nlayout)
    scale_bytes = gl.convert_layout(scale_bytes, nlayout)
    valid = gl.convert_layout(valid, nlayout)
    d = gl.arange(0, 128, layout=gl.SliceLayout(0, WORDS))
    raw = gl.load(
        data.to(gl.pointer_type(gl.uint32))[:, None] + d[None, :],
        valid[:, None] & (d[None, :] < 112),
        other=0,
    )
    rd = gl.arange(0, 64, layout=gl.SliceLayout(0, WORDS))
    rope = gl.load(
        (data + 448).to(gl.pointer_type(gl.uint32))[:, None] + rd[None, :] % 32,
        valid[:, None],
        other=0,
    )
    scales = gl.load(
        scale_bytes.to(gl.pointer_type(gl.int64)), valid, other=0x0808080808080808
    )
    return raw, rope, scales


@g.jit
def split_packed(raw, WORDS: gl.constexpr):
    groups = gl.permute(gl.reshape(raw, (64, 2, 2, 32)), (0, 3, 1, 2))
    even, odd = gl.split(groups)
    r0, r2 = gl.split(even)
    r1, r3 = gl.split(odd)
    return (
        gl.convert_layout(r0, WORDS),
        gl.convert_layout(r1, WORDS),
        gl.convert_layout(r2, WORDS),
        gl.convert_layout(r3, WORDS),
    )


@g.jit
def packed_scaled_pair(raw, factor, HIGH: gl.constexpr = False):
    # E4M3 values and the power-of-two scale both fit BF16 exactly.
    # The packed multiply supplies the single product rounding step.
    convert: gl.constexpr = (
        "v_cvt_pk_f32_fp8_sdwa $0, $1 src0_sel:WORD_1"
        if HIGH
        else "v_cvt_pk_f32_fp8 $0, $1"
    )
    pair = gl.inline_asm_elementwise(
        convert,
        constraints="=v,v",
        args=[raw],
        dtype=gl.uint64,
        is_pure=True,
        pack=1,
    )
    bf16 = gl.inline_asm_elementwise(
        "v_perm_b32 $0, $1, $2, $3",
        constraints="=v,v,v,s",
        args=[(pair >> 32).to(gl.uint32), pair.to(gl.uint32), 0x07060302],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )
    return gl.inline_asm_elementwise(
        "v_pk_mul_bf16 $0, $1, $2",
        constraints="=v,v,v",
        args=[bf16, factor],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@g.jit
def dequant_prefetched(
    raw,
    rope,
    scales,
    START: gl.constexpr,
    GATHER: gl.constexpr,
    PARENT: gl.constexpr,
    OP: gl.constexpr = 1,
    QK_ORDER: gl.constexpr = False,
):
    if OP == 0:
        raw = gl.inline_asm_elementwise(
            "v_mov_b32 $0, $1",
            constraints="=v,v",
            args=[raw],
            dtype=gl.uint32,
            is_pure=False,
            pack=1,
        )
    words: gl.constexpr = gl.BlockedLayout(
        [1, 4], GATHER.threads_per_warp, GATHER.warps_per_cta, GATHER.order
    )
    raw = gl.convert_layout(raw, words)
    scales = gl.convert_layout(scales, gl.SliceLayout(1, words))
    dw = gl.arange(0, 32, layout=gl.SliceLayout(0, words))
    e0 = ((scales >> (8 * (START // 64))) & 255).to(gl.uint32)
    e1 = ((scales >> (8 * (START // 64 + 1))) & 255).to(gl.uint32)
    e = gl.where(dw[None, :] < 16, e0[:, None], e1[:, None])
    factor = (e << 23) | (e << 7)
    pairs = gl.join(
        packed_scaled_pair(raw, factor), packed_scaled_pair(raw, factor, True)
    )
    low = pairs.to(gl.uint16).to(gl.bfloat16, bitcast=True)
    high = (pairs >> 16).to(gl.uint16).to(gl.bfloat16, bitcast=True)
    value = gl.convert_layout(gl.reshape(gl.join(low, high), (64, 128)), GATHER)
    d = gl.arange(0, 128, layout=gl.SliceLayout(0, GATHER))
    if START == 384:
        lo = (rope & 65535).to(gl.uint16).to(gl.bfloat16, bitcast=True)
        hi = (rope >> 16).to(gl.uint16).to(gl.bfloat16, bitcast=True)
        rope_values = gl.convert_layout(gl.reshape(gl.join(lo, hi), (64, 128)), GATHER)
        value = gl.where(d[None, :] < 64, value, rope_values)
    # The BW1101 native QK instructions consume four 4-element fragments
    # from each lane's 16 contiguous features before advancing to the next
    # 64-feature group. PV uses the ordinary token reduction layout.
    return gl.convert_layout(
        gl.permute(value, (1, 0)),
        gl.DotOperandLayout(OP, PARENT, 16 if QK_ORDER else 4),
        assert_trivial=QK_ORDER and GATHER.order[0] == 0,
    )


@g.jit
def cached_qk(
    query,
    raw,
    rope,
    scales,
    score,
    START: gl.constexpr,
    GATHER: gl.constexpr,
    PARENT: gl.constexpr,
):
    value = dequant_prefetched(raw, rope, scales, START, GATHER, PARENT, 1, True)
    return mfma(query, value, score)


@g.jit
def _add_i32(a, b):
    return a + b


@g.jit
def attention_raw_resident(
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
    FIXED_TILES: gl.constexpr = 0,
    FIXED_SPLITS: gl.constexpr = 0,
    SHORT_LIMIT: gl.constexpr = 0,
    ANALYTIC_B: gl.constexpr = 0,
    NATIVE_LANES: gl.constexpr = False,
    ORDERED_SEGMENTS: gl.constexpr = False,
):
    gl.static_assert(BK == 64 and ((BH == 16) | (BH == 32) | (BH == 64)))
    wm: gl.constexpr = BH // 16
    qparent: gl.constexpr = _layouts.AMDMFMALayout(3, [16, 16, 16], False, [wm, 4])
    vparent: gl.constexpr = _layouts.AMDMFMALayout(3, [16, 16, 16], False, [4, wm])
    pv_layout: gl.constexpr = gl.DotOperandLayout(0, vparent, 4)
    ph: gl.constexpr = gl.SliceLayout(1, qparent)
    vh: gl.constexpr = gl.SliceLayout(0, vparent)
    # On the four-wave H16 path, map a wave to 16 tokens. Each lane
    # fetches its 16 adjacent FP8 features as four words, so the native
    # width-16 QK fragment can be reinterpreted without a shared copy.
    lanes: gl.constexpr = [16, 4] if NATIVE_LANES else [8, 8]
    order: gl.constexpr = [0, 1] if NATIVE_LANES else [1, 0]
    gather: gl.constexpr = gl.BlockedLayout([1, 16], lanes, [4 * wm, 1], order)
    words: gl.constexpr = gl.BlockedLayout([1, 4], lanes, [4 * wm, 1], order)
    query_gather: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [wm, 4], [1, 0])
    qh = gl.arange(0, BH, layout=gl.SliceLayout(1, query_gather))
    qd = gl.arange(0, 512, layout=gl.SliceLayout(0, query_gather))
    ng = gl.arange(0, 64, layout=gl.SliceLayout(1, gather))
    h = gl.arange(0, BH, layout=ph)
    vd = gl.arange(0, 128, layout=gl.SliceLayout(1, vparent))
    hv = gl.arange(0, BH, layout=vh)
    part = gl.program_id(1)
    if ORDERED_SEGMENTS:
        first = gl.load(meta + part * 4)
        if first >= batch:
            return
        begin = gl.load(meta + part * 4 + 1)
        end = gl.load(meta + part * 4 + 2)
        partial_slot = gl.load(meta + part * 4 + 3)
        request_count = 1
        split0 = 0
    elif ANALYTIC_B:
        # With at most six payload tiles per partition, a final partial
        # request leaves at most five idle tiles, the cost of starting a
        # new request. Each partition therefore covers a single request.
        layout: gl.constexpr = gl.BlockedLayout([1], [64], [4 * wm], [0])
        bi = gl.arange(0, ANALYTIC_B, layout=layout)
        lens = gl.load(lengths + bi, bi < batch, other=0)
        counts = gl.cdiv(gl.maximum(lens, 1), BK)
        if HAS_EXTRA:
            extra_lens = gl.load(extra_lengths + bi, bi < batch, other=0)
            counts += gl.cdiv(gl.maximum(extra_lens, 0), BK)
        cost_sum = gl.sum(gl.where(bi < batch, counts + 5, 0), 0)
        capacity = gl.cdiv(cost_sum, 64)
        splits = gl.where(bi < batch, gl.cdiv(counts, capacity), 0)
        ends = gl.associative_scan(splits, 0, _add_i32)
        first = gl.sum(((bi < batch) & (ends <= part)).to(gl.int32), 0)
        before = gl.max(gl.where(ends <= part, ends, 0), 0)
        total = gl.max(ends, 0)
        split0 = part - before
        begin = split0 * capacity
        last_tile = gl.sum(gl.where(bi == gl.minimum(first, batch - 1), counts, 0), 0)
        end = gl.minimum(begin + capacity, last_tile)
        if gl.program_id(0) == 0:
            active = first < batch
            gl.store(meta + part * 8, first)
            gl.store(meta + part * 8 + 1, gl.where(active, begin, 0))
            gl.store(meta + part * 8 + 2, gl.minimum(first, batch - 1))
            gl.store(meta + part * 8 + 3, gl.where(active, end, last_tile))
            gl.store(meta + part * 8 + 4, gl.where(active, split0, 0))
            if active and split0 == 0:
                gl.store(prefix + first, before)
            if part == 0:
                gl.store(prefix + batch, total)
        if first >= batch:
            return
        request_count = 1
    elif FIXED_TILES:
        gl.static_assert(MAX_SHAPE and FIXED_SPLITS > 0)
        first = part // FIXED_SPLITS
        request_count = 1
        split0 = part % FIXED_SPLITS
        begin = split0 * FIXED_TILES
        end = begin + FIXED_TILES
    else:
        first = gl.load(meta + part * 8)
        if first >= batch:
            return
        begin = gl.load(meta + part * 8 + 1)
        last = gl.load(meta + part * 8 + 2)
        end = gl.load(meta + part * 8 + 3)
        split0 = gl.load(meta + part * 8 + 4)
        request_count = 1 if SHORT_LIMIT else last - first + 1
    base_h = gl.program_id(0) * BH
    for request in range(request_count):
        b = first + request
        length = gl.load(lengths + b)
        if FIXED_SPLITS == 1:
            if gl.program_id(0) == 0:
                gl.store(meta + part * 8 + 3, gl.cdiv(gl.maximum(length, 1), BK))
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
        if FIXED_TILES:
            lo = begin
            hi = end
        else:
            lo = gl.where(request == 0, begin, 0)
            hi = gl.where(request == request_count - 1, end, tiles)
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
        q0 = query_shared.slice(0, 128, 1).load(gl.DotOperandLayout(0, qparent, 16))
        q1 = query_shared.slice(128, 128, 1).load(gl.DotOperandLayout(0, qparent, 16))
        q2 = query_shared.slice(256, 128, 1).load(gl.DotOperandLayout(0, qparent, 16))
        q3 = query_shared.slice(384, 128, 1).load(gl.DotOperandLayout(0, qparent, 16))
        for tile in (gl.static_range if FIXED_TILES or SHORT_LIMIT else range)(
            0 if FIXED_TILES or SHORT_LIMIT else lo,
            SHORT_LIMIT if SHORT_LIMIT else (FIXED_TILES if FIXED_TILES else hi),
        ):
            t = lo + tile if FIXED_SPLITS > 1 or SHORT_LIMIT else tile
            if not SHORT_LIMIT or tile == 0 or t < hi:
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
                raw, rope, scales = fetch_packed(data, scale_bytes, valid, words)
                r0, r1, r2, r3 = split_packed(raw, words)
                score = gl.full((BH, 64), 0.0, gl.float32, qparent)
                # Native accumulates the upper 256 features before the lower 256.
                score = cached_qk(q2, r2, rope, scales, score, 256, gather, qparent)
                if NATIVE_LANES:
                    # Keep the last three QK fragments in BF16 for PV. The first
                    # fragment (r2) remains packed across softmax to limit VGPR use.
                    k3 = dequant_prefetched(
                        r3, rope, scales, 384, gather, qparent, 1, True
                    )
                    score = mfma(q3, k3, score)
                    k0 = dequant_prefetched(
                        r0, rope, scales, 0, gather, qparent, 1, True
                    )
                    score = mfma(q0, k0, score)
                    k1 = dequant_prefetched(
                        r1, rope, scales, 128, gather, qparent, 1, True
                    )
                    score = mfma(q1, k1, score)
                else:
                    score = cached_qk(q3, r3, rope, scales, score, 384, gather, qparent)
                    score = cached_qk(q0, r0, rope, scales, score, 0, gather, qparent)
                    score = cached_qk(q1, r1, rope, scales, score, 128, gather, qparent)
                valid_q = gl.convert_layout(valid, gl.SliceLayout(0, qparent))
                score = gl.where(valid_q[None, :], score, float("-inf"))
                new_m = gl.maximum(m, gl.max(score, 1))
                safe = gl.where(new_m == float("-inf"), 0.0, new_m)
                p = gl.exp2(gl.fma(score, scale_log2, -(safe * scale_log2)[:, None]))
                alpha = gl.exp2((m - safe) * scale_log2)
                den = den * alpha + gl.sum(p, 1)
                prob = gl.convert_layout(
                    gl.permute(p.to(gl.bfloat16), (1, 0)),
                    gl.DotOperandLayout(1, vparent, 4),
                )
                av = gl.convert_layout(alpha, vh)
                if NATIVE_LANES:
                    a1 = mfma(gl.convert_layout(k1, pv_layout), prob, a1 * av[None, :])
                    a0 = mfma(gl.convert_layout(k0, pv_layout), prob, a0 * av[None, :])
                    a3 = mfma(gl.convert_layout(k3, pv_layout), prob, a3 * av[None, :])
                    a2 = mfma(
                        dequant_prefetched(r2, rope, scales, 256, gather, vparent, 0),
                        prob,
                        a2 * av[None, :],
                    )
                else:
                    a0 = mfma(
                        dequant_prefetched(r0, rope, scales, 0, gather, vparent, 0),
                        prob,
                        a0 * av[None, :],
                    )
                    a1 = mfma(
                        dequant_prefetched(r1, rope, scales, 128, gather, vparent, 0),
                        prob,
                        a1 * av[None, :],
                    )
                    a2 = mfma(
                        dequant_prefetched(r2, rope, scales, 256, gather, vparent, 0),
                        prob,
                        a2 * av[None, :],
                    )
                    a3 = mfma(
                        dequant_prefetched(r3, rope, scales, 384, gather, vparent, 0),
                        prob,
                        a3 * av[None, :],
                    )
                gl.thread_barrier()
                m = new_m
        factor = gl.where(den != 0, 1.0 / den, 0.0)
        logs = gl.where(den != 0, gl.fma(m, scale_log2, gl.log2(den)), float("-inf"))
        natural = gl.where(den > 0, logs * 0.6931471805599453, float("inf"))
        if FIXED_TILES:
            whole = FIXED_SPLITS == 1
        elif MAX_SHAPE:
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
            if ORDERED_SEGMENTS:
                split = partial_slot
            elif FIXED_SPLITS or ANALYTIC_B:
                split = part
            else:
                split = gl.load(prefix + b) + gl.where(b == first, split0, 0)
            target_partial = partial + split * 64 * 512
            gl.store(target_partial + offset, a0 * fv[None, :])
            gl.store(target_partial + offset + 128, a1 * fv[None, :])
            gl.store(target_partial + offset + 256, a2 * fv[None, :])
            gl.store(target_partial + offset + 384, a3 * fv[None, :])
            gl.store(partial_lse + split * 64 + base_h + h, logs)
