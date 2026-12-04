# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Refresh BW1101 partition metadata only when GPU lengths change."""

import triton
import triton.language as tl

from .flash_mla_with_kvcache_model1 import _schedule


@triton.jit
def schedule_max_shape(
    metadata,
    prefix,
    batch,
    PARTS: tl.constexpr,
    TOPK: tl.constexpr,
    EXTRA_TOPK: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    OVERHEAD: tl.constexpr,
    BK: tl.constexpr,
):
    tiles: tl.constexpr = triton.cdiv(max(TOPK, 1), BK) + (
        triton.cdiv(EXTRA_TOPK, BK) if HAS_EXTRA else 0
    )
    payload = tl.cdiv(batch * (tiles + OVERHEAD), PARTS) + OVERHEAD
    tl.store(prefix, 0)
    now_idx = 0
    now_block = 0
    now_split = 0
    splits = 0
    for part in range(PARTS):
        base = metadata + part * 8
        tl.store(base, now_idx)
        tl.store(base + 1, now_block)
        tl.store(base + 4, now_split)
        remain = payload
        going = now_idx < batch
        while going:
            rest = tiles - now_block
            if remain >= rest + OVERHEAD:
                splits += now_split + 1
                tl.store(prefix + now_idx + 1, splits)
                remain -= rest + OVERHEAD
                now_idx += 1
                now_block = 0
                now_split = 0
                going = now_idx < batch
            else:
                if remain > OVERHEAD:
                    now_block += remain - OVERHEAD
                    now_split += 1
                going = False
        if now_block > 0:
            tl.store(base + 2, now_idx)
            tl.store(base + 3, now_block)
        else:
            tl.store(base + 2, now_idx - 1)
            tl.store(base + 3, tiles)


@triton.jit
def _order_segments(
    lengths,
    extra_lengths,
    metadata,
    scratch,
    batch,
    PARTS: tl.constexpr,
    BK: tl.constexpr,
):
    """Expand native partitions into independent request segments, longest first."""
    # At most one extra split per partition boundary. 96 slots fit the
    # single-wave sort below on this B32 / 64-partition dispatch.
    tl.static_assert(PARTS == 64)
    part = tl.arange(0, PARTS)
    start_request = tl.load(metadata + part * 8)
    start_tile = tl.load(metadata + part * 8 + 1)
    last_request = tl.load(metadata + part * 8 + 2)
    end_tile = tl.load(metadata + part * 8 + 3)
    count = tl.maximum(last_request - start_request + 1, 0)
    first_slot = tl.cumsum(count, 0) - count
    total = tl.sum(count, 0)
    slots = batch + PARTS
    queue = scratch + slots * 3
    for offset in range(tl.max(count, 0)):
        valid = offset < count
        request = start_request + offset
        main_length = tl.load(lengths + request, valid, other=0)
        extra_length = tl.load(extra_lengths + request, valid, other=0)
        tiles = tl.cdiv(tl.maximum(main_length, 1), BK) + tl.cdiv(
            tl.maximum(extra_length, 0), BK
        )
        begin = tl.where(offset == 0, start_tile, 0)
        end = tl.where(request == last_request, end_tile, tiles)
        record = scratch + (first_slot + offset) * 3
        tl.store(record, request, valid)
        tl.store(record + 1, begin, valid)
        tl.store(record + 2, end, valid)
    tl.debug_barrier()
    slot = tl.arange(0, 128)
    requests = tl.load(scratch + slot * 3, slot < total, other=0)
    starts = tl.load(scratch + slot * 3 + 1, slot < total, other=0)
    ends = tl.load(scratch + slot * 3 + 2, slot < total, other=0)
    # The low seven bits break ties by original slot. Combine still reads
    # those original slots in the native order, independent of CTA order.
    keys = tl.where(slot < total, (ends - starts) * 128 + 127 - slot, -1)
    order = 127 - (tl.sort(keys, descending=True) & 127)
    record = queue + slot * 4
    tl.store(
        record,
        tl.where(slot < total, tl.gather(requests, order, axis=0), batch),
        slot < slots,
    )
    tl.store(record + 1, tl.gather(starts, order, axis=0), slot < total)
    tl.store(record + 2, tl.gather(ends, order, axis=0), slot < total)
    tl.store(record + 3, order, slot < total)


@triton.jit
def schedule_if_changed(
    lengths,
    extra_lengths,
    metadata,
    prefix,
    previous,
    batch,
    PARTS: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    OVERHEAD: tl.constexpr,
    BK: tl.constexpr,
    BLOCK_B: tl.constexpr,
    SORT_SEGMENTS: tl.constexpr = False,
):
    b = tl.arange(0, BLOCK_B)
    current = tl.load(lengths + b, b < batch, other=0)
    old = tl.load(previous + 1 + b, b < batch, other=0)
    changed = tl.sum((current != old).to(tl.int32), 0) != 0
    if HAS_EXTRA:
        extra = tl.load(extra_lengths + b, b < batch, other=0)
        old_extra = tl.load(previous + 1 + batch + b, b < batch, other=0)
        changed |= tl.sum((extra != old_extra).to(tl.int32), 0) != 0
    initialized = tl.load(previous)
    if (initialized == 0) | changed:
        _schedule(
            lengths,
            extra_lengths,
            metadata,
            prefix,
            batch,
            PARTS,
            HAS_EXTRA,
            OVERHEAD,
            BK,
        )
        if SORT_SEGMENTS:
            _order_segments(
                lengths,
                extra_lengths,
                metadata,
                previous + 1 + 2 * batch,
                batch,
                PARTS,
                BK,
            )
        tl.store(previous + 1 + b, current, b < batch)
        if HAS_EXTRA:
            tl.store(previous + 1 + batch + b, extra, b < batch)
        tl.store(previous, 1)
