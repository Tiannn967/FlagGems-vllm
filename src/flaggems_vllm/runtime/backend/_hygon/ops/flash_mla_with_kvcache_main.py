# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Packed MODEL1 FP8/BF16 tile dequantization for BW1101."""
import triton
import triton.language as tl


@triton.jit
def _chunk(data, scales, valid, START: tl.constexpr):
    d = tl.arange(0, 128)
    raw = tl.load(
        data.to(tl.pointer_type(tl.float8e4nv))[:, None] + START + d[None, :],
        valid[:, None] & ((START + d[None, :]) < 448),
        other=0.0,
    )
    e0 = ((scales >> (8 * (START // 64))) & 255).to(tl.int32)
    e1 = ((scales >> (8 * (START // 64 + 1))) & 255).to(tl.int32)
    s0 = (e0 << 23).to(tl.float32, bitcast=True)
    s1 = (e1 << 23).to(tl.float32, bitcast=True)
    # gfx938 provides native FP8 -> FP32 conversion; direct FP8 -> BF16 is software.
    value = (
        raw.to(tl.float32) * tl.where(d[None, :] < 64, s0[:, None], s1[:, None])
    ).to(tl.bfloat16)
    if START == 384:
        rope = tl.load(
            (data + 448).to(tl.pointer_type(tl.bfloat16))[:, None] + d[None, :] - 64,
            valid[:, None] & (d[None, :] >= 64),
            other=0.0,
        )
        value = tl.where(d[None, :] < 64, value, rope)
    return value
