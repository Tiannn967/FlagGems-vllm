"""Independent FP32 oracle for selected tokens from packed MODEL1 caches."""

import math

import numpy as np
import torch
from threadpoolctl import threadpool_limits


def selected_values(cache, indices):
    page = cache.shape[1]
    capacity = cache.shape[0] * page
    ids = indices.to(torch.int64)
    valid = (ids >= 0) & (ids < capacity)
    safe = ids.clamp(0, capacity - 1)
    row = (safe // page) * cache.stride(0)
    slot = safe % page
    start = row + slot * 576
    size = cache.untyped_storage().nbytes() - cache.storage_offset()
    storage = cache.as_strided((size,), (1,))
    raw = storage[start[..., None] + torch.arange(448, device=cache.device)]
    rope = storage[start[..., None] + 448 + torch.arange(128, device=cache.device)]
    exponent = (
        storage[
            row[..., None]
            + page * 576
            + slot[..., None] * 8
            + torch.arange(7, device=cache.device)
        ]
        .cpu()
        .to(torch.int32)
    )
    scale = torch.ldexp(torch.ones_like(exponent, dtype=torch.float32), exponent - 127)
    scale = torch.where(exponent == 0, 0.0, scale)
    scale = torch.where(exponent == 255, float("inf"), scale)
    nope = raw.cpu().contiguous().view(torch.float8_e4m3fn).float()
    nope = nope.reshape(*ids.shape, 7, 64) * scale[..., None]
    nope = nope.flatten(-2)
    rope = rope.cpu().contiguous().view(torch.bfloat16).float()
    rope = rope.reshape(*ids.shape, 64)
    return torch.cat((nope, rope), dim=-1), valid.cpu()


def fp32_reference(
    q,
    cache,
    indices,
    *,
    topk_length,
    attn_sink=None,
    extra_k_cache=None,
    extra_indices_in_kvcache=None,
    extra_topk_length=None,
    softmax_scale=None,
    **_,
):
    torch.set_num_threads(8)
    values, valid = selected_values(cache, indices)
    position = torch.arange(indices.shape[-1])
    valid &= position < topk_length.cpu()[:, None, None]
    if extra_k_cache is not None:
        extra, extra_valid = selected_values(extra_k_cache, extra_indices_in_kvcache)
        extra_position = torch.arange(extra_indices_in_kvcache.shape[-1])
        extra_valid &= extra_position < extra_topk_length.cpu()[:, None, None]
        values = torch.cat((values, extra), dim=-2)
        valid = torch.cat((valid, extra_valid), dim=-1)
    # Use an independent CPU NumPy implementation. The vendor torch build's
    # threaded CPU logsumexp can crash after JIT compilation in this image.
    query = q.cpu().float()[:, 0].numpy()
    mask = valid[:, 0].numpy()
    keys = np.where(mask[..., None], values[:, 0].numpy(), np.float32(0))
    scale = softmax_scale if softmax_scale is not None else 1 / math.sqrt(q.shape[-1])
    with threadpool_limits(limits=8), np.errstate(
        over="ignore", invalid="ignore", divide="ignore"
    ):
        scores = (query @ keys.swapaxes(-1, -2)) * np.float32(scale)
        scores = np.where(mask[:, None], scores, np.float32(-np.inf))
        nonempty = mask.any(-1)
        maximum = np.where(nonempty[:, None], scores.max(-1), np.float32(0))
        weight = np.exp(scores - maximum[..., None])
        denominator = weight.sum(-1, dtype=np.float32)
        probabilities = np.divide(
            weight,
            denominator[..., None],
            out=np.zeros_like(weight),
            where=denominator[..., None] > 0,
        )
        output = probabilities @ keys
        lse = np.where(
            nonempty[:, None], np.log(denominator) + maximum, np.float32(np.inf)
        )
        if attn_sink is not None:
            sinks = attn_sink.cpu().float().numpy()[None]
            factor = np.float32(1) / (np.float32(1) + np.exp(sinks - lse))
            factor = np.where(sinks == np.inf, np.float32(0), factor)
            factor = np.where(nonempty[:, None], factor, np.float32(0))
            output *= factor[..., None]
    return torch.from_numpy(output[:, None]).to(q.dtype), torch.from_numpy(
        lse[..., None]
    )


def assert_flashmla_close(actual, expected):
    actual = actual.detach().cpu().float()
    expected = expected.detach().cpu().float()
    assert torch.equal(torch.isnan(actual), torch.isnan(expected))
    assert torch.equal(torch.isposinf(actual), torch.isposinf(expected))
    assert torch.equal(torch.isneginf(actual), torch.isneginf(expected))
    finite = torch.isfinite(expected)
    error = (actual - expected).abs()
    allowed = (error <= 1e-3) | (error <= expected.abs() * (2.01 / 128))
    assert torch.all(allowed | ~finite), error[finite].max().item()
    # A million-element float32 dot introduces enough summation error to
    # dominate the 5e-6 cosine criterion; compare in float64.
    left = torch.where(finite, actual, 0.0).double().flatten()
    right = torch.where(finite, expected, 0.0).double().flatten()
    denominator = torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right)
    if denominator:
        cosine_difference = 1 - torch.dot(left, right) / denominator
        assert cosine_difference <= 5e-6, cosine_difference.item()
