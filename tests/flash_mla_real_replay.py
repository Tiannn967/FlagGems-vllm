# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Lossless reconstruction and independent FP32 references for real MLA inputs.

Selected keys in the saved snapshots are already dequantized. Repacking uses
an exactly representable FP8 power-of-two scale and checks every selected value.
The smaller reconstructed caches are for correctness only. They must never
replace full-capacity performance inputs.
"""

import math

import numpy as np
import torch
from threadpoolctl import threadpool_limits


def pack_cache(keys, valid, page, device):
    b, sq, topk, dim = keys.shape
    assert sq == 1 and dim == 512
    cpu = keys.detach().float().contiguous().cpu()
    values = cpu.numpy().reshape(-1, 512)
    groups = values[:, :448].reshape(-1, 7, 64)
    maxima = np.abs(groups).max(-1)
    exponents = np.zeros_like(maxima, dtype=np.int32)
    nz = maxima > 0
    exponents[nz] = np.ceil(np.log2(maxima[nz] / np.float32(448))).astype(np.int32)
    assert np.all((exponents >= -126) & (exponents <= 127))
    scales = np.exp2(exponents.astype(np.float32))
    raw = torch.from_numpy((groups / scales[..., None]).copy()).to(torch.float8_e4m3fn)
    restored = (raw.float().numpy() * scales[..., None]).reshape(-1, 448)
    assert np.array_equal(
        restored, values[:, :448]
    ), "FP8 reconstruction changed selected KV values"
    rope = torch.from_numpy(values[:, 448:].copy()).to(torch.bfloat16)
    assert np.array_equal(rope.float().numpy(), values[:, 448:])
    count = values.shape[0]
    pages = math.ceil(count / page)
    stride = math.ceil(page * 584 / 576) * 576
    storage = np.zeros((pages, stride), dtype=np.uint8)
    # Keep the padded page axis: flattening across pages would copy a strided
    # NumPy slice and assignments would miss the actual storage.
    tokens = np.zeros((pages * page, 576), dtype=np.uint8)
    tokens[:count, :448] = raw.view(torch.uint8).numpy().reshape(count, 448)
    tokens[:count, 448:] = rope.view(torch.uint8).numpy().reshape(count, 128)
    storage[:, : page * 576] = tokens.reshape(pages, page * 576)
    encoded = np.zeros((pages * page, 8), dtype=np.uint8)
    encoded[:count, :7] = (exponents + 127).astype(np.uint8)
    storage[:, page * 576 : page * 584] = encoded.reshape(pages, page * 8)
    packed_raw = storage[:, : page * 576].copy().reshape(pages * page, 576)[:count]
    assert np.array_equal(packed_raw, tokens[:count])
    owner = torch.from_numpy(storage).to(device)
    cache = owner.as_strided((pages, page, 1, 584), (stride, 584, 584, 1))
    indices = torch.arange(count, dtype=torch.int32).reshape(b, 1, topk)
    indices[~valid.cpu()] = -1
    return cache, indices.to(device)


def make_input(data, page, device):
    q = data["q"].to(device)
    cache, indices = pack_cache(data["keys"], data["valid"], 256, device)
    kwargs = dict(
        q=q,
        k_cache=cache,
        block_table=None,
        cache_seqlens=None,
        head_dim_v=512,
        softmax_scale=data["scale"],
        is_fp8_kvcache=True,
        indices=indices,
        topk_length=data["lengths"][:, 0].contiguous().to(device),
        attn_sink=data["sink"].detach().float().to(device),
        extra_k_cache=None,
        extra_indices_in_kvcache=None,
        extra_topk_length=None,
    )
    if data["extra_keys"] is not None:
        extra, ids = pack_cache(data["extra_keys"], data["extra_valid"], page, device)
        kwargs.update(
            extra_k_cache=extra,
            extra_indices_in_kvcache=ids,
            extra_topk_length=data["lengths"][:, 1].contiguous().to(device),
        )
    return kwargs


def error(actual, expected, n, rtol=0.02, atol=0.002, oracle=False):
    a = actual[:n].detach().cpu().double().numpy().ravel()
    e = expected[:n].detach().cpu().double().numpy().ravel()
    finite = np.isfinite(a) & np.isfinite(e)
    delta = np.abs(a[finite] - e[finite])
    allowed = (
        ((delta <= 1e-3) | (delta <= np.abs(e[finite]) * (2.01 / 128)))
        if oracle
        else (delta <= atol + rtol * np.abs(e[finite]))
    )
    bad = int((~allowed).sum())
    masks = int(
        (
            (np.isnan(a) != np.isnan(e))
            | (np.isposinf(a) != np.isposinf(e))
            | (np.isneginf(a) != np.isneginf(e))
        ).sum()
    )
    denom = np.linalg.norm(a[finite]) * np.linalg.norm(e[finite])
    cosine = float(max(0, 1 - (a[finite] @ e[finite]) / denom)) if denom else 0
    bad_indices = np.flatnonzero(finite)[~allowed]
    violations = [
        dict(
            index=int(i),
            coordinates=list(map(int, np.unravel_index(i, actual[:n].shape))),
            actual=float(a[i]),
            expected=float(e[i]),
            abs_error=float(abs(a[i] - e[i])),
        )
        for i in bad_indices
    ]
    return dict(
        max_abs=float(delta.max(initial=0)),
        mae=float(delta.mean()) if delta.size else 0,
        rmse=float(np.sqrt(np.mean(delta * delta))) if delta.size else 0,
        bad_elements=bad,
        nonfinite_mismatch=masks,
        cosine_difference=cosine,
        violations=violations,
        nonfinite_indices=np.flatnonzero(
            (np.isnan(a) != np.isnan(e))
            | (np.isposinf(a) != np.isposinf(e))
            | (np.isneginf(a) != np.isneginf(e))
        ).tolist(),
        passes=bad == 0 and masks == 0 and (not oracle or cosine <= 5e-6),
    )


def fp32_saved_reference(data, *, output_dtype=torch.bfloat16):
    """Compute in FP32 and optionally retain O before the contract's BF16 cast."""
    q = data["q"].detach().float().numpy()[:, 0]
    k = data["keys"].numpy()[:, 0]
    valid = data["valid"].numpy()[:, 0].copy()
    lens = data["lengths"].numpy()
    valid &= np.arange(k.shape[1])[None] < lens[:, :1]
    if data["extra_keys"] is not None:
        ek = data["extra_keys"].numpy()[:, 0]
        ev = data["extra_valid"].numpy()[:, 0].copy()
        ev &= np.arange(ek.shape[1])[None] < lens[:, 1:2]
        k = np.concatenate((k, ek), axis=1)
        valid = np.concatenate((valid, ev), axis=1)
    k = np.where(valid[..., None], k, np.float32(0))
    with threadpool_limits(limits=2), np.errstate(
        over="ignore", invalid="ignore", divide="ignore"
    ):
        s = (q @ k.swapaxes(1, 2)) * np.float32(data["scale"])
        s = np.where(valid[:, None], s, np.float32(-np.inf))
        nonempty = valid.any(1)
        m = np.where(nonempty[:, None], s.max(2), np.float32(0))
        p = np.exp(s - m[..., None])
        den = p.sum(2, dtype=np.float32)
        p = np.divide(p, den[..., None], out=np.zeros_like(p), where=den[..., None] > 0)
        out = p @ k
        lse = np.where(nonempty[:, None], np.log(den) + m, np.float32(np.inf))
        sink = data["sink"].detach().float().numpy()[None]
        gain = 1 / (1 + np.exp(sink - lse))
        out *= np.where(nonempty[:, None], gain, np.float32(0))[..., None]
    return torch.from_numpy(out[:, None]).to(output_dtype), torch.from_numpy(
        lse[..., None]
    )
