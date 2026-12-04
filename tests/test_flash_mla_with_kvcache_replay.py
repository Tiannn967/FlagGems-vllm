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

"""DeepSeek V4.1 replay inputs against the installed native FlashMLA.

Full fifteen-dimensional inputs retain both caches' capacities and padded page
strides. Tensor contents are synthetic, with full topk lengths and boundary
indices. Seven-dimensional primary-cache inputs remain supported separately.
"""

import math
import os
from pathlib import Path

import pytest
import torch
import triton
import triton.language as tl
import yaml
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import _layouts

import flaggems_vllm
from benchmark.flash_mla_replay import (
    make_full_replay_input,
    validate_full_replay_shape,
)
from flaggems_vllm.ops.flash_mla_with_kvcache import get_mla_metadata
from flaggems_vllm.runtime.backend._hygon.ops.flash_mla_with_kvcache_main import (
    _chunk as _hygon_model1_chunk,
)
from flaggems_vllm.runtime.backend._hygon.ops.flash_mla_with_kvcache_model1 import (
    _dequant as _hygon_model1_dequant,
)
from flaggems_vllm.runtime.backend._hygon.ops.flash_mla_with_kvcache_raw_resident import (
    dequant_prefetched as _decode_cached_raw,
)
from flaggems_vllm.runtime.backend._hygon.ops.flash_mla_with_kvcache_raw_resident import (
    fetch_packed as _fetch_cached_raw,
)
from flaggems_vllm.runtime.backend._hygon.ops.flash_mla_with_kvcache_raw_resident import (
    split_packed as _split_cached_raw,
)
from flaggems_vllm.runtime.backend._hygon.ops.flash_mla_with_kvcache_resident import (
    resident_values as _resident_values,
)

from .flash_mla_replay_reference import assert_flashmla_close, fp32_reference
from .test_flash_mla_with_kvcache import generate_model1_fp8_kv_cache

try:
    from vllm.third_party.flashmla.flash_mla_interface import (
        flash_mla_with_kvcache as native_flash_mla,
    )
    from vllm.third_party.flashmla.flash_mla_interface import (
        get_mla_metadata as native_get_mla_metadata,
    )

    HAS_NATIVE_FLASHMLA = True
except ImportError:
    try:
        from flash_mla.flash_mla_interface import (
            flash_mla_with_kvcache as native_flash_mla,
        )
        from flash_mla.flash_mla_interface import (
            get_mla_metadata as native_get_mla_metadata,
        )

        HAS_NATIVE_FLASHMLA = True
    except ImportError:
        HAS_NATIVE_FLASHMLA = False


def _require_bw1101():
    from flaggems_vllm import runtime

    if not torch.cuda.is_available() or runtime.device.vendor_name != "hygon":
        pytest.skip("BW1101 MODEL1 kernel requires a Hygon device")
    if triton.runtime.driver.active.get_current_target().arch != "gfx938":
        pytest.skip("BW1101 MODEL1 kernel requires gfx938")


@triton.jit
def _decode_model1_byte_pairs(cache, actual, NATIVE_FLOW: tl.constexpr = False):
    token = tl.program_id(0) * 128 + tl.arange(0, 128)
    d = tl.arange(0, 128)
    data = cache + token * 576
    scales = tl.load((cache + 256 * 576 + token * 8).to(tl.pointer_type(tl.int64)))
    valid = tl.full((128,), True, tl.int1)
    if NATIVE_FLOW:
        full_d = tl.arange(0, 512)
        raw = tl.load(
            data.to(tl.pointer_type(tl.float8e4nv))[:, None] + full_d[None, :],
            full_d[None, :] < 448,
            other=0.0,
        )
        rope = tl.zeros((128, 64), tl.bfloat16)
        value = _hygon_model1_dequant(raw, rope, scales, 128, True)
        tl.store(actual + token[:, None] * 512 + full_d[None, :], value)
    else:
        for start in tl.static_range(0, 256, 128):
            value = _hygon_model1_chunk(data, scales, valid, start)
            tl.store(actual + token[:, None] * 256 + start + d[None, :], value)


@g.jit
def _decode_current_raw_byte_pairs(
    cache, actual, actual_pv, WM: gl.constexpr = 1, NATIVE: gl.constexpr = False
):
    lanes: gl.constexpr = [16, 4] if NATIVE else [8, 8]
    order: gl.constexpr = [0, 1] if NATIVE else [1, 0]
    gather: gl.constexpr = gl.BlockedLayout([1, 16], lanes, [4 * WM, 1], order)
    words: gl.constexpr = gl.BlockedLayout([1, 4], lanes, [4 * WM, 1], order)
    qp: gl.constexpr = _layouts.AMDMFMALayout(3, [16, 16, 16], False, [WM, 4])
    vp: gl.constexpr = _layouts.AMDMFMALayout(3, [16, 16, 16], False, [4, WM])
    qlayout: gl.constexpr = gl.DotOperandLayout(1, qp, 16 if NATIVE else 4)
    vlayout: gl.constexpr = gl.DotOperandLayout(0, vp, 4)
    n = gl.arange(0, 64, layout=gl.SliceLayout(1, gather)) + gl.program_id(0) * 64
    valid = gl.full((64,), True, gl.int1, gl.SliceLayout(1, gather))
    raw, rope, scales = _fetch_cached_raw(
        cache + n * 576, cache + 256 * 576 + n * 8, valid, words
    )
    blocks = _split_cached_raw(raw, words)
    qd = gl.arange(0, 128, layout=gl.SliceLayout(1, qlayout))
    qn = gl.arange(0, 64, layout=gl.SliceLayout(0, qlayout)) + gl.program_id(0) * 64
    vd = gl.arange(0, 128, layout=gl.SliceLayout(1, vlayout))
    vn = gl.arange(0, 64, layout=gl.SliceLayout(0, vlayout)) + gl.program_id(0) * 64
    for start in gl.static_range(0, 512, 128):
        key = _decode_cached_raw(
            blocks[start // 128], rope, scales, start, gather, qp, 1, NATIVE
        )
        value = _decode_cached_raw(
            blocks[start // 128], rope, scales, start, gather, vp, 0
        )
        gl.store(actual + qn[None, :] * 512 + start + qd[:, None], key)
        gl.store(actual_pv + vn[None, :] * 512 + start + vd[:, None], value)


@g.jit
def _decode_resident_byte_pairs(cache, actual, WM: gl.constexpr = 1):
    gather: gl.constexpr = gl.BlockedLayout([1, 16], [8, 8], [4 * WM, 1], [1, 0])
    parent: gl.constexpr = _layouts.AMDMFMALayout(3, [16, 16, 16], False, [WM, 4])
    layout: gl.constexpr = gl.DotOperandLayout(1, parent, 4)
    n = gl.arange(0, 64, layout=gl.SliceLayout(1, gather)) + gl.program_id(0) * 64
    valid = gl.full((64,), True, gl.int1, gl.SliceLayout(1, gather))
    d = gl.arange(0, 128, layout=gl.SliceLayout(1, layout))
    output_n = (
        gl.arange(0, 64, layout=gl.SliceLayout(0, layout)) + gl.program_id(0) * 64
    )
    for start in gl.static_range(0, 512, 128):
        value = _resident_values(
            cache + n * 576, cache + 256 * 576 + n * 8, valid, start, gather, parent
        )
        gl.store(actual + output_n[None, :] * 512 + start + d[:, None], value)


@g.jit
def _probe_packed_large_offset(
    cache,
    raw_out,
    rope_out,
    scale_out,
    OFFSET: gl.constexpr,
):
    words: gl.constexpr = gl.BlockedLayout([1, 4], [8, 8], [4, 1], [1, 0])
    nl: gl.constexpr = gl.SliceLayout(1, words)
    dl: gl.constexpr = gl.SliceLayout(0, words)
    n = gl.arange(0, 64, layout=nl)
    data = n.to(gl.uint32) * 576 + OFFSET
    scale_bytes = n.to(gl.uint32) * 8 + OFFSET + 64 * 576
    valid = n < 63
    raw, rope, scales = _fetch_cached_raw(
        cache + data.to(gl.int64),
        cache + scale_bytes.to(gl.int64),
        valid,
        words,
    )
    d = gl.arange(0, 128, layout=dl)
    rd = gl.arange(0, 64, layout=dl)
    gl.store(raw_out + n[:, None] * 128 + d[None, :], raw)
    gl.store(rope_out + n[:, None] * 64 + rd[None, :], rope)
    gl.store(scale_out + n, scales)


@pytest.mark.flash_mla_with_kvcache
def test_bw1101_model1_packed_load_crosses_2gib():
    _require_bw1101()
    offset = 2**31 - 4096 - 1024
    values = (
        (torch.arange(64 * 576, dtype=torch.int64) % 256).to(torch.uint8).view(64, 576)
    )
    scales = (torch.arange(64 * 8, dtype=torch.int64) % 256).to(torch.uint8).view(64, 8)
    cache = torch.empty(offset + 64 * 584, dtype=torch.uint8, device="cuda")
    cache[offset : offset + 64 * 576].copy_(values.flatten())
    cache[offset + 64 * 576 :].copy_(scales.flatten())
    expected_raw = torch.zeros((64, 128), dtype=torch.uint32)
    expected_raw[:, :112] = values[:, :448].contiguous().view(torch.uint32)
    expected_rope = values[:, 448:].contiguous().view(torch.uint32).repeat(1, 2)
    expected_scales = scales.contiguous().view(torch.int64).flatten()
    expected_raw[-1] = 0
    expected_rope[-1] = 0
    expected_scales[-1] = 0x0808080808080808
    actual_raw = torch.empty((64, 128), dtype=torch.uint32, device="cuda")
    actual_rope = torch.empty((64, 64), dtype=torch.uint32, device="cuda")
    actual_scales = torch.empty(64, dtype=torch.int64, device="cuda")
    _probe_packed_large_offset[(1,)](
        cache,
        actual_raw,
        actual_rope,
        actual_scales,
        offset,
        num_warps=4,
    )
    raw_cpu = actual_raw.cpu()
    bad = torch.nonzero(raw_cpu != expected_raw)
    assert torch.equal(raw_cpu, expected_raw), (
        bad[:8].tolist(),
        [(raw_cpu[r, d].item(), expected_raw[r, d].item()) for r, d in bad[:8]],
    )
    assert torch.equal(actual_rope.cpu(), expected_rope)
    assert torch.equal(actual_scales.cpu(), expected_scales)


@pytest.mark.flash_mla_with_kvcache
@pytest.mark.parametrize(
    "dequant_path",
    [
        "chunk",
        "native_flow",
        "resident",
        "resident32",
        "current_raw",
        "current_raw32",
        "current_raw64",
        "current_raw_normals",
        "native_lanes16",
        "native_lanes32",
    ],
)
def test_bw1101_model1_dequant_all_byte_pairs(dequant_path):
    _require_bw1101()
    cache = torch.zeros((1, 256, 1, 584), dtype=torch.uint8, device="cuda")
    codes = torch.arange(256, dtype=torch.int32, device="cuda").to(torch.uint8)
    scale_codes = codes
    if dequant_path == "current_raw_normals":
        scale_codes = torch.where(
            (codes > 0) & (codes < 10), torch.zeros_like(codes), codes
        )
    flat = cache.view(-1)
    flat[: 256 * 576].view(256, 576)[:, :256] = codes[None, :]
    flat[256 * 576 :].view(256, 8)[:, :7] = scale_codes[:, None]
    native_flow = dequant_path != "chunk"
    actual = torch.empty(
        (256, 512 if native_flow else 256), dtype=torch.bfloat16, device="cuda"
    )
    actual_pv = None
    if dequant_path in (
        "current_raw",
        "current_raw32",
        "current_raw64",
        "current_raw_normals",
        "native_lanes16",
        "native_lanes32",
    ):
        actual_pv = torch.empty_like(actual)
        wm = (
            4
            if dequant_path == "current_raw64"
            else (2 if dequant_path in ("current_raw32", "native_lanes32") else 1)
        )
        _decode_current_raw_byte_pairs[(4,)](
            cache,
            actual,
            actual_pv,
            wm,
            dequant_path.startswith("native_lanes"),
            num_warps=4 * wm,
        )
    elif dequant_path in ("resident", "resident32"):
        wm = 2 if dequant_path == "resident32" else 1
        _decode_resident_byte_pairs[(4,)](cache, actual, wm, num_warps=4 * wm)
    else:
        _decode_model1_byte_pairs[(2,)](cache, actual, native_flow, num_warps=4)

    # The reference uses PyTorch's CPU E4M3FN conversion, independently of
    # FlagTree's converter, and the packed cache's FP32 exponent-byte scales.
    # The vendor runtime enables CPU denormal flushing. Preserve its setting
    # while computing a reference that retains the GPU kernel's subnormals.
    tiny = torch.tensor([1], dtype=torch.int32).view(torch.float32)
    was_flushing = (tiny * 1.0).view(torch.int32).item() == 0
    assert torch.set_flush_denormal(False)
    try:
        raw = codes.cpu().view(torch.float8_e4m3fn).to(torch.bfloat16)
        scales = (scale_codes.cpu().to(torch.int32) << 23).view(torch.float32)
        expected = scales.to(torch.bfloat16)[:, None] * raw[None, :]
    finally:
        torch.set_flush_denormal(was_flushing)
    actual = actual.cpu()[:, :256]
    nan = torch.isnan(expected)
    assert torch.equal(torch.isnan(actual), nan)
    assert torch.equal(actual.view(torch.int16)[~nan], expected.view(torch.int16)[~nan])
    if actual_pv is not None:
        pv = actual_pv.cpu()[:, :256]
        assert torch.equal(torch.isnan(pv), nan)
        assert torch.equal(pv.view(torch.int16)[~nan], expected.view(torch.int16)[~nan])


@pytest.mark.flash_mla_with_kvcache
@pytest.mark.parametrize("length", [1, 128])
def test_bw1101_model1_out_buffer_and_reserved_fp8_bytes(length):
    _require_bw1101()
    if not HAS_NATIVE_FLASHMLA:
        pytest.skip("The installed native FlashMLA reference is unavailable")
    cache = torch.zeros((1, 256, 1, 584), dtype=torch.uint8, device="cuda")
    flat = cache.view(-1)
    flat[256 * 576 : 256 * 576 + 8] = 127
    q = torch.full((8, 1, 64, 512), 0.01, dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(q)
    kwargs = dict(
        is_fp8_kvcache=True,
        indices=torch.zeros((8, 1, 128), dtype=torch.int32, device="cuda"),
        topk_length=torch.full((8,), length, dtype=torch.int32, device="cuda"),
    )
    native_meta, _ = native_get_mla_metadata()
    candidate_meta, _ = get_mla_metadata()
    for code in (0x00, 0x80, 0x01, 0x7E, 0x7F, 0xFF):
        flat[0] = code
        expected, expected_lse = native_flash_mla(
            q, cache, None, None, 512, native_meta, **kwargs
        )
        actual, actual_lse = flaggems_vllm.flash_mla_with_kvcache(
            q, cache, None, None, 512, candidate_meta, out=out, **kwargs
        )
        assert actual.data_ptr() == out.data_ptr()
        torch.testing.assert_close(
            actual, expected, rtol=0.02, atol=0.002, equal_nan=True
        )
        torch.testing.assert_close(
            actual_lse, expected_lse, rtol=5e-4, atol=5e-4, equal_nan=True
        )


@pytest.mark.flash_mla_with_kvcache
@pytest.mark.parametrize("start_empty", [False, True])
@pytest.mark.parametrize("batch", [8, 16, 24, 32])
@pytest.mark.parametrize("has_extra", [True, False])
def test_bw1101_model1_graph_length_updates(start_empty, batch, has_extra):
    """A captured fused scheduler must consume the new length buffers."""
    _require_bw1101()
    if not HAS_NATIVE_FLASHMLA:
        pytest.skip("The installed native FlashMLA reference is unavailable")
    torch.manual_seed(4156)
    q = torch.randn((batch, 1, 64, 512), dtype=torch.bfloat16, device="cuda")
    cache = generate_model1_fp8_kv_cache(2, 256, device="cuda")
    extra = generate_model1_fp8_kv_cache(4, 128, device="cuda")
    lengths = torch.full(
        (batch,), 0 if start_empty else 128, dtype=torch.int32, device="cuda"
    )
    extra_lengths = torch.full(
        (batch,), 0 if start_empty else 512, dtype=torch.int32, device="cuda"
    )
    args = dict(
        q=q,
        k_cache=cache,
        block_table=None,
        cache_seqlens=None,
        head_dim_v=512,
        is_fp8_kvcache=True,
        indices=torch.randint(
            0, 512, (batch, 1, 128), dtype=torch.int32, device="cuda"
        ),
        topk_length=lengths,
        extra_k_cache=extra,
        extra_indices_in_kvcache=torch.randint(
            0, 512, (batch, 1, 512), dtype=torch.int32, device="cuda"
        ),
        extra_topk_length=extra_lengths,
    )
    if not has_extra:
        for key in ("extra_k_cache", "extra_indices_in_kvcache", "extra_topk_length"):
            args.pop(key)
    meta, _ = get_mla_metadata()
    flaggems_vllm.flash_mla_with_kvcache(**args, tile_scheduler_metadata=meta)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output, lse = flaggems_vllm.flash_mla_with_kvcache(
            **args, tile_scheduler_metadata=meta
        )
    for main, other in (
        ([0, 1, 63, 64, 65, 127, 128, 1], [0, 0, 1, 64, 128, 129, 511, 512]),
        ([128] * 8, [512] * 8),
        ([128] * 8, [512] * 8),
        ([128] * 8, [1] + [512] * 7),
        ([1] + [128] * 7, [1] + [512] * 7),
        ([0] * 8, [0] * 8),
        ([0] * 8, [0] * 8),
    ):
        lengths.copy_(
            torch.tensor(main * (batch // 8), dtype=torch.int32, device="cuda")
        )
        extra_lengths.copy_(
            torch.tensor(other * (batch // 8), dtype=torch.int32, device="cuda")
        )
        output.fill_(float("nan"))
        lse.fill_(float("nan"))
        graph.replay()
        native_meta, _ = native_get_mla_metadata()
        expected, expected_lse = native_flash_mla(
            **args, tile_scheduler_metadata=native_meta
        )
        torch.testing.assert_close(output, expected, rtol=0.02, atol=0.002)
        torch.testing.assert_close(lse, expected_lse, rtol=5e-4, atol=5e-4)
        if meta._bw1101_schedule in (
            "analytic_lengths",
            "dynamic_lengths",
            "direct_lengths",
        ):
            # Native stores begin/end request before begin/end tile. Compare
            # the active ranges and split prefixes after every length update.
            native_schedule = native_meta.tile_scheduler_metadata[:, [0, 2, 1, 3, 4]]
            active = native_schedule[:, 0] < batch
            torch.testing.assert_close(
                meta.tile_scheduler_metadata[:, 0] < batch, active
            )
            torch.testing.assert_close(
                meta.tile_scheduler_metadata[active, :5],
                native_schedule[active],
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                meta.num_splits, native_meta.num_splits, rtol=0, atol=0
            )
            if batch == 32 and has_extra:
                main_sizes = lengths.cpu().tolist()
                extra_sizes = extra_lengths.cpu().tolist()
                expected = []
                for first, begin, last, end, _ in (
                    native_schedule[active].cpu().tolist()
                ):
                    for row in range(first, last + 1):
                        tiles = (max(main_sizes[row], 1) + 63) // 64 + (
                            max(extra_sizes[row], 0) + 63
                        ) // 64
                        expected.append(
                            (
                                row,
                                begin if row == first else 0,
                                end if row == last else tiles,
                                len(expected),
                            )
                        )
                queue = meta._bw1101_segment_queue.cpu().tolist()
                live = [tuple(entry) for entry in queue if entry[0] < batch]
                assert live == sorted(
                    expected, key=lambda segment: (segment[1] - segment[2], segment[3])
                )
    graph.reset()


@pytest.mark.flash_mla_with_kvcache
@pytest.mark.parametrize("batch", [8, 32])
@pytest.mark.parametrize("has_extra", [False, True])
def test_bw1101_model1_repeated_calls_graph(batch, has_extra):
    _require_bw1101()
    if not HAS_NATIVE_FLASHMLA:
        pytest.skip("The installed native FlashMLA reference is unavailable")
    torch.manual_seed(6017)
    q = torch.randn((batch, 1, 64, 512), dtype=torch.bfloat16, device="cuda")
    cache = generate_model1_fp8_kv_cache(2, 256, device="cuda")
    lengths = torch.full((batch,), 128, dtype=torch.int32, device="cuda")
    args = dict(
        q=q,
        k_cache=cache,
        block_table=None,
        cache_seqlens=None,
        head_dim_v=512,
        is_fp8_kvcache=True,
        indices=torch.randint(
            0, 512, (batch, 1, 128), dtype=torch.int32, device="cuda"
        ),
        topk_length=lengths,
    )
    other_lengths = torch.full((batch,), 512, dtype=torch.int32, device="cuda")
    if has_extra:
        args.update(
            extra_k_cache=generate_model1_fp8_kv_cache(4, 128, device="cuda"),
            extra_indices_in_kvcache=torch.randint(
                0, 512, (batch, 1, 512), dtype=torch.int32, device="cuda"
            ),
            extra_topk_length=other_lengths,
        )
    meta, _ = get_mla_metadata()
    flaggems_vllm.flash_mla_with_kvcache(**args, tile_scheduler_metadata=meta)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        results = [
            flaggems_vllm.flash_mla_with_kvcache(**args, tile_scheduler_metadata=meta)
            for _ in range(16)
        ]
    for main, other in ((128, 512), (65, 129), (0, 0), (1, 1), (128, 512)):
        lengths.fill_(main)
        other_lengths.fill_(other)
        native_meta, _ = native_get_mla_metadata()
        expected, expected_lse = native_flash_mla(
            **args, tile_scheduler_metadata=native_meta
        )
        for _ in range(3):
            for output, lse in results:
                output.fill_(float("nan"))
                lse.fill_(float("nan"))
            graph.replay()
            for output, lse in results:
                torch.testing.assert_close(output, expected, rtol=0.02, atol=0.002)
                torch.testing.assert_close(lse, expected_lse, rtol=5e-4, atol=5e-4)
            counters = getattr(meta, "_bw1101_completion_counters", None)
            if counters is not None:
                assert torch.count_nonzero(counters).item() == 0
    graph.reset()


def _replay_shapes():
    # Prefer the complete twelve cases reconstructed from the user's workbook.
    # The fallback is the seven-dimensional primary-cache trace projection.
    shapes = [[batch, 1, 64, 512, 512, 128, 256] for batch in (8, 16, 24, 32)]
    shape_file = os.environ.get("FLASH_MLA_REPLAY_SHAPE_FILE")
    default_full_file = (
        Path(__file__).resolve().parents[1]
        / "FlagTune"
        / "shape-config"
        / "DeepSeek-V4.1-Flash-Hygon-replay-all-c1-32-d500-t15-flashmla-full.yaml"
    )
    if not shape_file and default_full_file.is_file():
        shape_file = default_full_file
    if shape_file:
        config = yaml.safe_load(Path(shape_file).read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("Replay shape file must contain an operator mapping")
        entry = config.get("flash_mla_with_kvcache")
        if not isinstance(entry, dict):
            raise ValueError("Replay shape file lacks flash_mla_with_kvcache")
        shapes = entry.get("shapes")
    if not isinstance(shapes, list) or not shapes:
        raise ValueError("Replay shapes must be a nonempty list")

    validated = []
    for shape in shapes:
        if isinstance(shape, (list, tuple)) and len(shape) == 15:
            validated.append(validate_full_replay_shape(shape))
            continue
        if (
            not isinstance(shape, (list, tuple))
            or len(shape) != 7
            or any(type(dim) is not int or dim <= 0 for dim in shape)
        ):
            raise ValueError(f"Expected seven or fifteen replay dimensions: {shape}")
        batch, seq_q, heads, d_k, d_v, topk, page = shape
        if seq_q != 1 or heads not in (64, 128) or (d_k, d_v) != (512, 512):
            raise ValueError(f"Unsupported MODEL1 replay shape: {shape}")
        validated.append((batch, seq_q, heads, d_k, d_v, topk, page))
    return list(dict.fromkeys(validated))


def _assert_cache_layout(cache, num_pages, page_size, token_bytes, page_stride):
    assert cache.shape == (num_pages, page_size, 1, token_bytes)
    assert cache.dtype == torch.uint8
    assert cache.stride(0) == page_stride
    assert cache.stride(1) == token_bytes
    assert cache.stride(-1) == 1
    assert cache.storage_offset() == 0
    assert cache.untyped_storage().nbytes() == num_pages * page_stride
    assert cache.is_contiguous() == (page_stride == page_size * token_bytes)


def _assert_full_input_layout(shape, q, cache, kwargs):
    batch, seq_q, heads, d_k, _, topk, page = shape[:7]
    num_pages, token_bytes, page_stride = shape[7:10]
    assert q.shape == (batch, seq_q, heads, d_k)
    assert q.dtype == torch.bfloat16
    _assert_cache_layout(cache, num_pages, page, token_bytes, page_stride)
    assert kwargs["indices"].shape == (batch, seq_q, topk)
    assert kwargs["indices"].min().item() == 0
    assert kwargs["indices"].max().item() == num_pages * page - 1
    assert kwargs["topk_length"].shape == (batch,)
    assert torch.all(kwargs["topk_length"] == topk).item()
    assert kwargs["is_fp8_kvcache"] is True
    assert "out" not in kwargs
    extra_pages, extra_page, extra_bytes, extra_topk, extra_stride = shape[10:]
    if extra_pages:
        _assert_cache_layout(
            kwargs["extra_k_cache"],
            extra_pages,
            extra_page,
            extra_bytes,
            extra_stride,
        )
        assert kwargs["extra_indices_in_kvcache"].shape == (
            batch,
            seq_q,
            extra_topk,
        )
        assert kwargs["extra_indices_in_kvcache"].min().item() == 0
        assert (
            kwargs["extra_indices_in_kvcache"].max().item()
            == extra_pages * extra_page - 1
        )
        assert kwargs["extra_topk_length"].shape == (batch,)
        assert torch.all(kwargs["extra_topk_length"] == extra_topk).item()
    else:
        assert "extra_k_cache" not in kwargs
        assert "extra_indices_in_kvcache" not in kwargs
        assert "extra_topk_length" not in kwargs


@pytest.mark.flash_mla_with_kvcache
@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_NATIVE_FLASHMLA),
    reason="A GPU and native FlashMLA are required for replay accuracy",
)
@pytest.mark.parametrize(
    "shape",
    _replay_shapes(),
    ids=lambda shape: (
        f"batch{shape[0]}-extra-page{shape[11]}"
        if len(shape) == 15
        else f"batch{shape[0]}"
    ),
)
def test_flash_mla_with_kvcache_replay(shape):
    batch, seq_q, heads, d_k, d_v, topk, page = shape[:7]
    device = flaggems_vllm.device
    full_input = len(shape) == 15
    if full_input:
        q, cache, _, _, _, kwargs = make_full_replay_input(
            shape, device=device, seed=17
        )
        _assert_full_input_layout(shape, q, cache, kwargs)
    else:
        torch.manual_seed(4100 + batch)
        q = torch.randn(batch, seq_q, heads, d_k, dtype=torch.bfloat16, device=device)
        q = q * 0.1
        num_pages = math.ceil(topk / page) + 4
        cache = generate_model1_fp8_kv_cache(num_pages, page, device=device)
        indices = torch.randint(
            num_pages * page,
            (batch, seq_q, topk),
            dtype=torch.int32,
            device=device,
        )
        lengths = torch.randint(1, topk + 1, (batch,), dtype=torch.int32, device=device)
        lengths[0] = 1
        lengths[-1] = topk
        sinks = torch.randn(heads, dtype=torch.float32, device=device)
        sinks[0] = float("-inf")
        sinks[1] = float("inf")
        kwargs = dict(
            is_fp8_kvcache=True,
            indices=indices,
            topk_length=lengths,
            attn_sink=sinks,
        )

    native_meta, _ = native_get_mla_metadata()
    actual_meta, _ = get_mla_metadata()
    expected, expected_lse = native_flash_mla(
        q, cache, None, None, d_v, native_meta, **kwargs
    )
    actual, actual_lse = flaggems_vllm.flash_mla_with_kvcache(
        q, cache, None, None, d_v, actual_meta, **kwargs
    )

    assert actual.shape == expected.shape == (batch, seq_q, heads, d_v)
    assert actual.dtype == expected.dtype == torch.bfloat16
    assert actual_lse.shape == expected_lse.shape == (batch, heads, seq_q)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.002)
    torch.testing.assert_close(actual_lse, expected_lse, rtol=5e-4, atol=5e-4)
    if full_input:
        oracle, oracle_lse = fp32_reference(q, cache, **kwargs)
        assert_flashmla_close(actual, oracle)
        assert_flashmla_close(expected, oracle)
        torch.testing.assert_close(actual_lse.cpu(), oracle_lse, rtol=5e-4, atol=5e-4)
    assert torch.count_nonzero(actual[:, :, 1, :]).item() == 0
    if full_input:
        # Benchmarks reuse each implementation's metadata for a configuration.
        # Check that its first and subsequent calls preserve the same result.
        expected_reused, expected_lse_reused = native_flash_mla(
            q, cache, None, None, d_v, native_meta, **kwargs
        )
        actual_reused, actual_lse_reused = flaggems_vllm.flash_mla_with_kvcache(
            q, cache, None, None, d_v, actual_meta, **kwargs
        )
        torch.testing.assert_close(
            actual_reused, expected_reused, rtol=0.02, atol=0.002
        )
        torch.testing.assert_close(
            actual_lse_reused, expected_lse_reused, rtol=5e-4, atol=5e-4
        )
        torch.testing.assert_close(actual_reused, actual, rtol=0, atol=0)
        torch.testing.assert_close(actual_lse_reused, actual_lse, rtol=0, atol=0)
        torch.testing.assert_close(expected_reused, expected, rtol=0, atol=0)
        torch.testing.assert_close(expected_lse_reused, expected_lse, rtol=0, atol=0)
        # Captured output buffers must be overwritten, and Q values must be
        # read again on replay rather than retained by a host specialization.
        native_graph, candidate_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(native_graph):
            graph_ref, graph_ref_lse = native_flash_mla(
                q, cache, None, None, d_v, native_meta, **kwargs
            )
        with torch.cuda.graph(candidate_graph):
            graph_out, graph_lse = flaggems_vllm.flash_mla_with_kvcache(
                q, cache, None, None, d_v, actual_meta, **kwargs
            )
        for tensor in (graph_ref, graph_ref_lse, graph_out, graph_lse):
            tensor.fill_(float("nan"))
        torch.cuda.synchronize()
        native_graph.replay()
        candidate_graph.replay()
        torch.cuda.synchronize()
        assert_flashmla_close(graph_out, oracle)
        torch.testing.assert_close(graph_lse.cpu(), oracle_lse, rtol=5e-4, atol=5e-4)
        torch.testing.assert_close(graph_out, graph_ref, rtol=0.02, atol=0.002)
        q.mul_(1.25)
        torch.cuda.synchronize()
        native_graph.replay()
        candidate_graph.replay()
        torch.cuda.synchronize()
        changed_ref, changed_lse = fp32_reference(q, cache, **kwargs)
        assert_flashmla_close(graph_out, changed_ref)
        torch.testing.assert_close(graph_lse.cpu(), changed_lse, rtol=5e-4, atol=5e-4)
        native_graph.reset()
        candidate_graph.reset()
        for scale in (10.0, 100.0):
            stress_q = q * scale
            stress_native, stress_native_lse = native_flash_mla(
                stress_q, cache, None, None, d_v, native_meta, **kwargs
            )
            stress_out, stress_lse = flaggems_vllm.flash_mla_with_kvcache(
                stress_q, cache, None, None, d_v, actual_meta, **kwargs
            )
            stress_ref, stress_ref_lse = fp32_reference(stress_q, cache, **kwargs)
            assert_flashmla_close(stress_out, stress_ref)
            assert_flashmla_close(stress_native, stress_ref)
            torch.testing.assert_close(
                stress_lse.cpu(), stress_ref_lse, rtol=5e-4, atol=5e-4
            )
        mixed = dict(kwargs)
        mixed["topk_length"] = torch.tensor(
            ([0, 1, 16, 63, 64, 65, 127, 128] * ((batch + 7) // 8))[:batch],
            device=device,
            dtype=torch.int32,
        )
        if "extra_topk_length" in mixed:
            mixed["extra_topk_length"] = torch.tensor(
                ([0, 1, 64, 127, 128, 129, 511, 512] * ((batch + 7) // 8))[:batch],
                device=device,
                dtype=torch.int32,
            )
        mixed_native_meta, _ = native_get_mla_metadata()
        mixed_candidate_meta, _ = get_mla_metadata()
        mixed_native, mixed_native_lse = native_flash_mla(
            q, cache, None, None, d_v, mixed_native_meta, **mixed
        )
        mixed_out, mixed_lse = flaggems_vllm.flash_mla_with_kvcache(
            q, cache, None, None, d_v, mixed_candidate_meta, **mixed
        )
        mixed_ref, mixed_ref_lse = fp32_reference(q, cache, **mixed)
        assert_flashmla_close(mixed_out, mixed_ref)
        assert_flashmla_close(mixed_native, mixed_ref)
        torch.testing.assert_close(mixed_lse.cpu(), mixed_ref_lse, rtol=5e-4, atol=5e-4)
    out_error = (actual.float() - expected.float()).abs().max().item()
    lse_error = (actual_lse - expected_lse).abs().max().item()
    print(
        f"replay_shape={list(shape)} out_max_error={out_error:.8g} "
        f"lse_max_error={lse_error:.8g} metadata_reuse_checked={full_input}"
    )
