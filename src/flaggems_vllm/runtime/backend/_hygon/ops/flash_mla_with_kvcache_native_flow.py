# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""BW1101 native-flow MLA: fused online attention and FP32 split/combine."""
import torch

from .flash_mla_with_kvcache_model1 import (
    LOG2E,
    _attention,
    _combine,
)
from .flash_mla_with_kvcache_raw_resident import attention_raw_resident
from .flash_mla_with_kvcache_schedule import schedule_if_changed, schedule_max_shape


def sparse_decode_native_flow(
    q,
    kv,
    indices,
    *,
    attn_sink,
    topk_length,
    extra_kv,
    extra_indices,
    extra_topk_length,
    out,
    lse,
    sm_scale,
    sched_meta=None,
):
    """Fuse packed KV decode, online attention, and FP32 split normalization."""
    batch = q.shape[0]
    extra = extra_kv is not None
    cache = kv.view(torch.uint8)
    extra_cache = extra_kv.view(torch.uint8) if extra else cache
    extra_ids = extra_indices if extra else indices
    extra_lengths = extra_topk_length if extra else topk_length
    topk = indices.shape[-1]
    extra_topk = extra_ids.shape[-1]
    bk = 64
    # The installed BW1101 native kernel allocates one scheduler partition per
    # compute unit (measured as64), independently of the BW1000 PR policy.
    parts = torch.cuda.get_device_properties(q.device).multi_processor_count
    max_shape = not extra and parts == 64 and batch in (16, 24, 32) and topk == 2 * bk
    analytic = (
        parts == 64
        and topk == 128
        and (
            (extra and extra_topk == 512 and batch in (8, 16, 24))
            or (not extra and batch == 8)
        )
    )
    ordered_segments = (
        batch == 32 and extra and parts == 64 and topk == 128 and extra_topk == 512
    )
    length_state_size = 1 + 2 * batch
    segment_slots = batch + parts
    # Three temporary words (request, begin, end) and four queue words
    # (request, begin, end, original split slot) per possible segment.
    state_size = length_state_size + (7 * segment_slots if ordered_segments else 0)
    key = (
        batch,
        parts,
        bk,
        topk,
        extra_topk,
        extra,
        q.device,
        max_shape,
        ordered_segments,
    )
    workspace = (
        getattr(sched_meta, "_native_flow_workspace", None)
        if sched_meta is not None
        else None
    )
    if workspace is None:
        workspace = (
            torch.empty((parts, 8), dtype=torch.int32, device=q.device),
            torch.empty(batch + 1, dtype=torch.int32, device=q.device),
            torch.empty((batch + parts, 64, 512), dtype=torch.float32, device=q.device),
            torch.empty((batch + parts, 64), dtype=torch.float32, device=q.device),
            (
                torch.empty(0, dtype=torch.int32, device=q.device)
                if max_shape
                else torch.zeros(state_size, dtype=torch.int32, device=q.device)
            ),
        )
        if max_shape:
            schedule_max_shape[(1,)](
                workspace[0],
                workspace[1],
                batch,
                parts,
                topk,
                extra_topk,
                extra,
                5,
                bk,
                num_warps=1,
            )
        if sched_meta is not None:
            sched_meta._native_flow_workspace = workspace
            sched_meta._native_flow_key = key
            sched_meta._bw1101_pipeline = "native_flow"
            sched_meta.tile_scheduler_metadata = workspace[0]
            sched_meta.num_splits = workspace[1]
            sched_meta._bw1101_schedule = (
                "direct_lengths"
                if max_shape
                else ("analytic_lengths" if analytic else "dynamic_lengths")
            )
    else:
        assert sched_meta._native_flow_key == key
    schedule, prefix, partial, partial_lse, previous_lengths = workspace
    if not max_shape and not analytic:
        schedule_if_changed[(1,)](
            topk_length,
            extra_lengths,
            schedule,
            prefix,
            previous_lengths,
            batch,
            parts,
            extra,
            5,
            bk,
            1 << (batch - 1).bit_length(),
            ordered_segments,
            num_warps=1,
        )
    # All maximum-capacity tiles are scheduled. Kernels read live lengths and
    # mask invalid entries, including when lengths change during graph replay.
    sink = attn_sink if attn_sink is not None else lse
    # For these unsplit main requests, the native payload covers both tiles,
    # and its remaining budget is too small to start the next request.
    unsplit = max_shape
    fixed_tiles = 2 if unsplit else 0
    fixed_splits = 1 if unsplit else 0
    if extra and batch > 32:
        kernel = _attention
        grid = (parts,)
        tail = (True, max_shape)
        warps = 8
        options = {"mmac_layout_force": 1}
        geometry = (64, 512, bk, warps)
    else:
        heads = 16 if extra or batch in (8, 16, 24) else 32
        kernel = attention_raw_resident
        grid = (64 // heads, batch * fixed_splits if fixed_tiles else parts)
        if ordered_segments:
            grid = (64 // heads, batch + parts)
        short_limit = (2 if extra else 1) if batch == 8 and parts == 64 else 0
        tail = (
            heads,
            max_shape,
            fixed_tiles,
            fixed_splits,
            short_limit,
            (1 << (batch - 1).bit_length()) if analytic else 0,
            heads == 16,
            ordered_segments,
        )
        warps = 4 * (heads // 16)
        options = {}
        geometry = (heads, 512, bk, warps)
    if sched_meta is not None:
        sched_meta._bw1101_attention_grid = grid
        sched_meta._bw1101_config = geometry
        sched_meta._bw1101_cta_order = (
            "partition" if extra and batch > 32 else "head_then_partition"
        )
    if ordered_segments:
        schedule = previous_lengths[length_state_size + 3 * segment_slots :].view(
            segment_slots, 4
        )
        if sched_meta is not None:
            sched_meta._bw1101_segment_queue = schedule
            sched_meta._bw1101_cta_order = "head_then_longest_segment"
    kernel[grid](
        q,
        cache,
        cache.stride(0),
        indices,
        topk_length,
        extra_cache,
        extra_cache.stride(0),
        extra_ids,
        extra_lengths,
        schedule,
        prefix,
        partial,
        partial_lse,
        out,
        lse,
        sink,
        sm_scale * LOG2E,
        batch,
        topk,
        cache.shape[1].bit_length() - 1,
        extra,
        extra_topk,
        extra_cache.shape[1].bit_length() - 1,
        attn_sink is not None,
        bk,
        *tail,
        num_warps=warps,
        num_stages=1,
        **options,
    )
    if sched_meta is not None:
        sched_meta._bw1101_combine = "single_partition" if unsplit else "launched"
    if not unsplit:
        _combine[(batch, 16)](
            partial,
            partial_lse,
            prefix,
            sink,
            out,
            lse,
            attn_sink is not None,
            4,
            True,
            num_warps=4,
        )
