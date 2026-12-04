# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Synthetic MODEL1 inputs that preserve the complete captured cache layout.

These helpers belong to tests/benchmarks, never to the production operator.
The replay provides metadata, not tensor values; lengths are full and indices
cover the complete cache capacity, with explicit page/capacity boundary probes.
"""

import torch

FULL_REPLAY_SHAPE_DESC = (
    "batch, seq_q, num_heads_q, head_dim_k, head_dim_v, topk, main_page_size, "
    "main_num_pages, main_token_bytes, main_page_stride, extra_num_pages, "
    "extra_page_size, extra_token_bytes, extra_topk, extra_page_stride"
)


def validate_full_replay_shape(shape):
    if (
        not isinstance(shape, (tuple, list))
        or len(shape) != 15
        or any(type(dim) is not int for dim in shape)
        or any(dim <= 0 for dim in shape[:10])
        or any(dim < 0 for dim in shape[10:])
    ):
        raise ValueError(f"Expected a complete 15-integer FlashMLA shape: {shape!r}")
    (
        batch,
        seq_q,
        heads,
        d_k,
        d_v,
        topk,
        page,
        num_pages,
        token_bytes,
        page_stride,
        extra_pages,
        extra_page,
        extra_bytes,
        extra_topk,
        extra_stride,
    ) = shape
    if seq_q != 1 or heads not in (64, 128) or (d_k, d_v) != (512, 512):
        raise ValueError(f"Unsupported MODEL1 query layout: {shape!r}")
    if (
        token_bytes != 584
        or topk % 64
        or num_pages * page < topk
        or page_stride < page * token_bytes
        or page_stride % 16
    ):
        raise ValueError(f"Invalid primary MODEL1 cache layout: {shape!r}")
    if extra_pages == 0:
        if any(shape[10:]):
            raise ValueError(f"Absent extra cache requires five zero fields: {shape!r}")
    elif (
        any(dim <= 0 for dim in shape[10:])
        or extra_bytes != 584
        or extra_topk % 64
        or extra_pages * extra_page < extra_topk
        or extra_stride < extra_page * extra_bytes
        or extra_stride % 16
    ):
        raise ValueError(f"Invalid extra MODEL1 cache layout: {shape!r}")
    return tuple(shape)


def generate_model1_fp8_kv_cache(
    num_pages, page_block_size, h_kv=1, d_nope=448, d_rope=64, device="cuda"
):
    """Generate the existing contiguous MODEL1 benchmark cache layout."""
    assert h_kv == 1, "FlashMLA sparse decode currently supports h_kv == 1"
    total_tokens = num_pages * page_block_size
    token_data_bytes = d_nope + d_rope * 2
    scale_bytes = 8
    nope_data = (
        torch.randn(total_tokens, d_nope, dtype=torch.bfloat16, device=device) * 0.1
    )
    groups = nope_data.reshape(total_tokens, 7, 64).float()
    block_max = torch.clamp(groups.abs().amax(dim=-1), min=1e-4)
    exponent = torch.ceil(torch.log2(block_max / 448.0))
    scales = torch.exp2(exponent)
    fp8_data = (
        torch.clamp(groups / scales[:, :, None], -448.0, 448.0)
        .reshape(total_tokens, d_nope)
        .to(torch.float8_e4m3fn)
    )
    rope_data = (
        torch.randn(total_tokens, d_rope, dtype=torch.bfloat16, device=device) * 0.1
    )
    data_bytes = torch.empty(
        total_tokens, token_data_bytes, dtype=torch.uint8, device=device
    )
    data_bytes[:, :d_nope] = fp8_data.view(torch.uint8).reshape(total_tokens, d_nope)
    data_bytes[:, d_nope:] = rope_data.view(torch.uint8).reshape(total_tokens, 128)
    encoded_scales = torch.zeros(
        total_tokens, scale_bytes, dtype=torch.uint8, device=device
    )
    encoded_scales[:, :7] = torch.clamp(exponent + 127.0, 0, 255).to(torch.uint8)
    kv_cache = torch.zeros(
        num_pages, page_block_size, h_kv, 584, dtype=torch.uint8, device=device
    )
    page_flat = kv_cache.view(num_pages, -1)
    page_flat[:, : page_block_size * token_data_bytes] = data_bytes.reshape(
        num_pages, page_block_size * token_data_bytes
    )
    page_flat[:, page_block_size * token_data_bytes :] = encoded_scales.reshape(
        num_pages, page_block_size * scale_bytes
    )
    return kv_cache


def _make_padded_cache(num_pages, page_size, page_stride, device, chunk_pages=1024):
    storage = torch.empty(num_pages, page_stride, dtype=torch.uint8, device=device)
    storage.fill_(0xA5)
    # MODEL1 stores every token's 576-byte data first, then all 8-byte scales.
    # The cache tensor's token stride is metadata; copy entire packed pages.
    payload = storage[:, : page_size * 584]
    for start in range(0, num_pages, chunk_pages):
        count = min(chunk_pages, num_pages - start)
        packed = generate_model1_fp8_kv_cache(count, page_size, device=device)
        payload[start : start + count].copy_(packed.reshape(count, -1))
        del packed
    return storage.as_strided(
        (num_pages, page_size, 1, 584), (page_stride, 584, 584, 1)
    )


def _make_indices(batch, seq_q, topk, num_pages, page_size, device):
    capacity = num_pages * page_size
    indices = torch.randint(
        capacity, (batch, seq_q, topk), dtype=torch.int32, device=device
    )
    probes = [0, page_size - 1, min(page_size, capacity - 1), capacity - 1]
    indices[..., : min(topk, len(probes))] = torch.tensor(
        probes[:topk], dtype=torch.int32, device=device
    )
    return indices


def make_full_replay_input(shape, device, dtype=torch.bfloat16, seed=17):
    """Return the benchmark input tuple with exact cache capacity and strides."""
    shape = validate_full_replay_shape(shape)
    if dtype != torch.bfloat16:
        raise ValueError("Complete MODEL1 replay requires a bfloat16 query")
    (
        batch,
        seq_q,
        heads,
        d_k,
        d_v,
        topk,
        page,
        num_pages,
        _,
        page_stride,
        extra_pages,
        extra_page,
        _,
        extra_topk,
        extra_stride,
    ) = shape
    torch.manual_seed(seed)
    q = torch.randn(batch, seq_q, heads, d_k, dtype=dtype, device=device) * 0.1
    cache = _make_padded_cache(num_pages, page, page_stride, device)
    indices = _make_indices(batch, seq_q, topk, num_pages, page, device)
    sinks = torch.randn(heads, dtype=torch.float32, device=device)
    sinks[0], sinks[1] = float("-inf"), float("inf")
    kwargs = dict(
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=sinks,
        topk_length=torch.full((batch,), topk, dtype=torch.int32, device=device),
    )
    if extra_pages:
        kwargs.update(
            extra_k_cache=_make_padded_cache(
                extra_pages, extra_page, extra_stride, device
            ),
            extra_indices_in_kvcache=_make_indices(
                batch, seq_q, extra_topk, extra_pages, extra_page, device
            ),
            extra_topk_length=torch.full(
                (batch,), extra_topk, dtype=torch.int32, device=device
            ),
        )
    return q, cache, None, None, d_v, kwargs
