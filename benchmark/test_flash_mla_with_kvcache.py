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

import dataclasses
import math
import os
import random
import statistics
from typing import Optional

import pytest
import torch
import yaml

import flaggems_vllm

from . import base
from .flash_mla_replay import (
    FULL_REPLAY_SHAPE_DESC,
    generate_model1_fp8_kv_cache,
    make_full_replay_input,
    validate_full_replay_shape,
)

try:
    from vllm.third_party.flashmla.flash_mla_interface import (
        flash_mla_with_kvcache as cuda_flash_mla,
    )
    from vllm.third_party.flashmla.flash_mla_interface import (
        get_mla_metadata as cuda_get_mla_metadata,
    )

    HAS_CUDA_FLASHMLA = True
    CUDA_FLASHMLA_SOURCE = "vllm.third_party.flashmla.flash_mla_interface"
except ImportError:
    try:
        # HCU vLLM packages FlashMLA separately instead of under vllm.third_party.
        from flash_mla.flash_mla_interface import (
            flash_mla_with_kvcache as cuda_flash_mla,
        )
        from flash_mla.flash_mla_interface import (
            get_mla_metadata as cuda_get_mla_metadata,
        )

        HAS_CUDA_FLASHMLA = True
        CUDA_FLASHMLA_SOURCE = "flash_mla.flash_mla_interface"
    except ImportError:
        HAS_CUDA_FLASHMLA = False
        CUDA_FLASHMLA_SOURCE = None

from flaggems_vllm.ops.flash_mla_with_kvcache import (
    get_mla_metadata as triton_get_mla_metadata,
)

# Match the operator selected by the backend registration and functional tests.
triton_flash_mla = flaggems_vllm.flash_mla_with_kvcache

FP8_MAX = 448.0


@dataclasses.dataclass
class TestParam:
    __test__ = False

    batch: int
    topk: int = 0
    seqlen: int = 0
    h_q: int = 128
    h_kv: int = 1
    d_qk: int = 576
    d_v: int = 512
    page_block_size: int = 64
    num_pages: Optional[int] = None
    is_fp8: bool = True
    have_attn_sink: bool = False
    have_topk_length: bool = False
    extra_topk: int = 0
    extra_page_block_size: int = 64
    extra_num_pages: Optional[int] = None
    use_out: bool = False
    causal: bool = True
    dtype: torch.dtype = torch.bfloat16
    device: torch.device = flaggems_vllm.device


_counter = 0


def _init_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def generate_v32_fp8_kv_cache(
    num_pages, page_block_size, h_kv=1, d_nope=512, d_rope=64, device="cuda"
):
    """Generate V32 FP8 KV cache data (656 bytes per token)."""
    total_tokens = num_pages * page_block_size

    nope_data = (
        torch.randn(total_tokens, h_kv, d_nope, dtype=torch.bfloat16, device=device)
        * 0.1
    )
    nope_flat = nope_data.reshape(-1, d_nope)
    groups = nope_flat.reshape(-1, 4, 128)
    scales = groups.float().abs().amax(dim=-1) / FP8_MAX
    scales = scales.clamp(min=1e-12)
    quantized = (groups.float() / scales[:, :, None]).clamp(-FP8_MAX, FP8_MAX)
    fp8_data = quantized.reshape(-1, d_nope).to(torch.float8_e4m3fn)

    rope_data = (
        torch.randn(total_tokens, h_kv, d_rope, dtype=torch.bfloat16, device=device)
        * 0.1
    )

    kv_cache = torch.zeros(
        num_pages, page_block_size, h_kv, 656, dtype=torch.uint8, device=device
    )
    kv_cache[:, :, :, :512] = fp8_data.view(torch.uint8).reshape(
        num_pages, page_block_size, h_kv, 512
    )
    kv_cache[:, :, :, 512:528] = (
        scales.reshape(num_pages, page_block_size, h_kv, 4)
        .to(torch.float32)
        .view(torch.uint8)
        .reshape(num_pages, page_block_size, h_kv, 16)
    )
    kv_cache[:, :, :, 528:656] = (
        rope_data.reshape(num_pages, page_block_size, h_kv, d_rope)
        .view(torch.uint8)
        .reshape(num_pages, page_block_size, h_kv, 128)
    )
    return kv_cache


def _cuda_wrapper(
    q,
    k_cache,
    block_table,
    cache_seqlens,
    head_dim_v,
    replay_native_meta=None,
    replay_candidate_meta=None,
    **kwargs,
):
    meta = replay_native_meta
    if meta is None:
        meta, _ = cuda_get_mla_metadata()
    return cuda_flash_mla(
        q, k_cache, block_table, cache_seqlens, head_dim_v, meta, **kwargs
    )


def _triton_wrapper(
    q,
    k_cache,
    block_table,
    cache_seqlens,
    head_dim_v,
    replay_native_meta=None,
    replay_candidate_meta=None,
    **kwargs,
):
    meta = replay_candidate_meta
    if meta is None:
        meta, _ = triton_get_mla_metadata()
    return triton_flash_mla(
        q, k_cache, block_table, cache_seqlens, head_dim_v, meta, **kwargs
    )


class FlashMLAWithKVCacheBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = (
        "batch, seq_q, num_heads_q, head_dim_k, head_dim_v, topk, page_block_size"
    )

    def __init__(self):
        super().__init__(
            "flash_mla_with_kvcache",
            _cuda_wrapper,
            [torch.bfloat16],
        )
        self.set_gems(_triton_wrapper)

    def set_shapes(self, shape_file_path=None):
        self.shapes = []
        self._replay_params = None
        self._full_replay_shapes = None
        self._replay_latency_pair = None
        if shape_file_path is None:
            return
        with open(shape_file_path, encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        if config is None:
            return
        if not isinstance(config, dict):
            raise ValueError("FlashMLA shape file must contain a YAML mapping")
        if self.op_name not in config:
            return
        op_config = config[self.op_name]
        if not isinstance(op_config, dict):
            raise ValueError(f"{self.op_name} shape config must be a mapping")
        shapes = op_config.get("shapes")
        if not isinstance(shapes, list) or not shapes:
            raise ValueError(f"{self.op_name} requires a nonempty shapes list")
        lengths = {
            len(shape) if isinstance(shape, (list, tuple)) else None for shape in shapes
        }
        if lengths == {15}:
            self._full_replay_shapes = [
                validate_full_replay_shape(shape) for shape in shapes
            ]
            self.shapes = self._full_replay_shapes
            self.shape_desc = FULL_REPLAY_SHAPE_DESC
            return
        if lengths != {7}:
            raise ValueError(
                "FlashMLA shapes must consistently contain seven or fifteen dimensions"
            )
        params = [self.replay_param_from_shape(shape) for shape in shapes]
        self.shapes = [tuple(shape) for shape in shapes]
        self.shape_desc = self.DEFAULT_SHAPE_DESC
        self._replay_params = params

    @staticmethod
    def replay_param_from_shape(shape):
        """Bind the seven logged dimensions to a sparse decode workload.

        The trace does not record dtype, cache capacity or optional arguments.
        Use the existing BF16/FP8 benchmark defaults: MODEL1 has a sink, dynamic
        topk lengths and 512 cache pages, without an extra cache. V32 has a sink
        without dynamic lengths. Neither passes an output buffer, matching the
        HCU FlashMLA reference interface, which has no out keyword argument.
        """
        if (
            not isinstance(shape, (list, tuple))
            or len(shape) != 7
            or any(type(dim) is not int or dim <= 0 for dim in shape)
        ):
            raise ValueError(
                f"Invalid FlashMLA replay shape {shape!r}: expected seven positive integers"
            )
        batch, seq_q, h_q, d_qk, d_v, topk, page_block_size = shape
        if (
            seq_q != 1
            or h_q not in (64, 128)
            or d_qk not in (512, 576)
            or d_v != 512
            or topk % 64
        ):
            raise ValueError(
                f"Unsupported FlashMLA replay shape {shape!r}: requires seq_q=1, "
                "h_q=64/128, d_qk=512/576, d_v=512 and topk divisible by 64"
            )
        return TestParam(
            batch=batch,
            topk=topk,
            h_q=h_q,
            d_qk=d_qk,
            d_v=d_v,
            page_block_size=page_block_size,
            num_pages=512 if d_qk == 512 else None,
            is_fp8=True,
            have_attn_sink=True,
            have_topk_length=d_qk == 512,
            use_out=False,
        )

    def get_input_iter(self, dtype):
        if self._full_replay_shapes is not None:
            for shape in self._full_replay_shapes:
                self._replay_latency_pair = None
                inputs = make_full_replay_input(shape, device=self.device, dtype=dtype)
                kwargs = inputs[-1]
                kwargs["replay_native_meta"], _ = cuda_get_mla_metadata()
                kwargs["replay_candidate_meta"], _ = triton_get_mla_metadata()
                yield inputs
            return
        params = (
            self._replay_params
            if self._replay_params is not None
            else self.get_performance_test_params()
        )
        for param in params:
            yield from self.make_input(dataclasses.replace(param, dtype=dtype))

    def record_shapes(
        self, q, k_cache, block_table, cache_seqlens, head_dim_v, **kwargs
    ):
        if self._full_replay_shapes is not None:
            extra_cache = kwargs.get("extra_k_cache")
            extra_indices = kwargs.get("extra_indices_in_kvcache")
            return [
                *q.shape,
                head_dim_v,
                kwargs["indices"].shape[-1],
                k_cache.shape[1],
                k_cache.shape[0],
                k_cache.shape[-1],
                k_cache.stride(0),
                extra_cache.shape[0] if extra_cache is not None else 0,
                extra_cache.shape[1] if extra_cache is not None else 0,
                extra_cache.shape[-1] if extra_cache is not None else 0,
                extra_indices.shape[-1] if extra_indices is not None else 0,
                extra_cache.stride(0) if extra_cache is not None else 0,
            ]
        if self._replay_params is None:
            return super().record_shapes(
                q, k_cache, block_table, cache_seqlens, head_dim_v, **kwargs
            )
        return [*q.shape, head_dim_v, kwargs["indices"].shape[-1], k_cache.shape[1]]

    def get_latency(self, op, *args, **kwargs):
        if self._full_replay_shapes is None:
            return super().get_latency(op, *args, **kwargs)
        if base.Config.mode != base.consts.BenchMode.CUDAGRAPH:
            raise ValueError("Complete FlashMLA replay uses --mode cudagraph")
        if self._replay_latency_pair is None:
            rounds = int(os.environ.get("FLASH_MLA_REPLAY_ROUNDS", "3"))
            samples = int(os.environ.get("FLASH_MLA_REPLAY_SAMPLES", "10"))
            rep_ms = float(os.environ.get("FLASH_MLA_REPLAY_REP_MS", "50"))
            if rounds < 1 or samples < 1 or not math.isfinite(rep_ms) or rep_ms <= 0:
                raise ValueError("FlashMLA replay timing budgets must be positive")
            funcs = {
                "native": lambda: self.torch_op(*args, **kwargs),
                "candidate": lambda: self.gems_op(*args, **kwargs),
            }
            # Initialize native planning and finish candidate compilation/autotune
            # before timing repeated calls on each input's own reusable metadata.
            funcs["native"]()
            funcs["candidate"]()
            base.torch_device_fn.synchronize()
            round_latencies = {name: [] for name in funcs}
            for round_idx in range(rounds):
                timings = {name: [] for name in funcs}
                for sample_idx in range(samples):
                    order = ("native", "candidate")
                    if (round_idx + sample_idx) % 2:
                        order = order[::-1]
                    for name in order:
                        timings[name].append(
                            base.do_bench_cudagraph(
                                funcs[name], rep=rep_ms, return_mode="median"
                            )
                        )
                for name in funcs:
                    round_latencies[name].append(statistics.median(timings[name]))
            self._replay_latency_pair = {
                name: statistics.median(values)
                for name, values in round_latencies.items()
            }
            print(
                f"FlashMLA full replay timing: rounds={rounds}, samples={samples}, "
                f"rep_ms={rep_ms:g}, schedule=reuse_per_configuration, "
                f"native_round_ms={round_latencies['native']}, "
                f"candidate_round_ms={round_latencies['candidate']}"
            )
        if op is self.torch_op:
            return self._replay_latency_pair["native"]
        if op is self.gems_op:
            return self._replay_latency_pair["candidate"]
        raise ValueError(
            "Complete FlashMLA replay can time only its native/candidate pair"
        )

    @staticmethod
    def get_performance_test_params():
        cases = (
            # V32 sparse FP8 decode (d_qk=576, 656-byte cache): GLM-5.2 decodes
            # with 64 heads, topk 2048 and 64-token pages, over a batch sweep
            # that crosses the partition counts the backends schedule with; the
            # rest vary topk, page size and head count.
            [
                TestParam(
                    batch=batch,
                    topk=2048,
                    h_q=64,
                    d_qk=576,
                    is_fp8=True,
                    have_attn_sink=True,
                    use_out=True,
                )
                for batch in [1, 2, 8, 16, 20, 21, 32, 64, 80, 128]
            ]
            + [
                TestParam(
                    batch=64,
                    topk=topk,
                    h_q=64,
                    d_qk=576,
                    is_fp8=True,
                    have_attn_sink=True,
                    use_out=True,
                )
                for topk in [128, 512, 1024, 4096]
            ]
            + [
                TestParam(
                    batch=128,
                    topk=topk,
                    h_q=128,
                    d_qk=576,
                    is_fp8=True,
                    have_attn_sink=True,
                    use_out=True,
                )
                for topk in [512, 2048]
            ]
            + [
                TestParam(
                    batch=batch,
                    topk=2048,
                    h_q=64,
                    d_qk=576,
                    page_block_size=page_block_size,
                    is_fp8=True,
                    have_attn_sink=True,
                    use_out=True,
                )
                for batch, page_block_size in [(16, 16), (16, 2), (64, 16), (64, 2)]
            ]
            # MODEL1 sparse FP8 decode (log-like d_qk=512, 584-byte cache):
            # DeepSeek-V4 decodes with 64 heads, topk 128 and dynamic lengths,
            # either alone or with an extra cache of 512 tokens in 64-token
            # pages or 8192 in pages of 2.
            + [
                TestParam(
                    batch=batch,
                    topk=128,
                    h_q=64,
                    d_qk=512,
                    num_pages=512,
                    is_fp8=True,
                    have_attn_sink=True,
                    have_topk_length=True,
                    use_out=True,
                    extra_topk=extra_topk,
                    extra_page_block_size=extra_page_block_size,
                    extra_num_pages=512,
                )
                for extra_topk, extra_page_block_size in [(0, 64), (512, 64), (8192, 2)]
                for batch in [1, 8, 32, 128, 512]
            ]
            + [
                TestParam(
                    batch=128,
                    topk=topk,
                    h_q=64,
                    d_qk=512,
                    num_pages=512,
                    is_fp8=True,
                    have_attn_sink=True,
                    have_topk_length=True,
                    use_out=True,
                )
                for topk in [512, 1024]
            ]
            + [
                TestParam(
                    batch=batch,
                    topk=128,
                    h_q=64,
                    d_qk=512,
                    num_pages=512,
                    is_fp8=True,
                    have_attn_sink=True,
                    have_topk_length=True,
                    use_out=True,
                )
                for batch in [20, 21]
            ]
            + [
                TestParam(
                    batch=256,
                    topk=128,
                    h_q=128,
                    d_qk=512,
                    num_pages=512,
                    is_fp8=True,
                    have_attn_sink=True,
                    have_topk_length=True,
                    use_out=True,
                )
            ]
            # Dense BF16 decode: seq_q=1 only.
            + [
                TestParam(
                    batch=128,
                    topk=0,
                    seqlen=seqlen,
                    h_q=128,
                    d_qk=576,
                    is_fp8=False,
                )
                for seqlen in [256, 512, 1024, 2048, 4096]
            ]
        )
        return cases

    @staticmethod
    def make_input(param: TestParam):
        global _counter
        _init_seed(_counter)
        _counter += 1

        batch = param.batch
        h_q = param.h_q
        h_kv = param.h_kv
        d_qk = param.d_qk
        d_v = param.d_v
        page_block_size = param.page_block_size
        dtype = param.dtype
        device = param.device

        q = torch.randn(batch, 1, h_q, d_qk, dtype=dtype, device=device) / 10
        kwargs = {}

        if param.topk > 0:
            topk = param.topk
            num_pages = param.num_pages or (math.ceil(topk / page_block_size) + 4)
            if d_qk == 576:
                k_cache = generate_v32_fp8_kv_cache(
                    num_pages, page_block_size, h_kv, device=device
                )
            elif d_qk == 512:
                k_cache = generate_model1_fp8_kv_cache(
                    num_pages, page_block_size, h_kv, device=device
                )
            else:
                raise ValueError(f"Unsupported sparse d_qk: {d_qk}")

            total_tokens = num_pages * page_block_size
            indices = torch.randint(
                0, total_tokens, (batch, 1, topk), dtype=torch.int32, device=device
            )

            kwargs["is_fp8_kvcache"] = True
            kwargs["indices"] = indices

            if param.have_attn_sink:
                attn_sink = torch.randn(h_q, dtype=torch.float32, device=device)
                mask = torch.randn(h_q, dtype=torch.float32, device=device)
                attn_sink[mask < -0.5] = float("-inf")
                attn_sink[mask > 0.5] = float("+inf")
                kwargs["attn_sink"] = attn_sink

            if param.have_topk_length:
                kwargs["topk_length"] = torch.randint(
                    1, topk + 1, (batch,), dtype=torch.int32, device=device
                )

            if param.extra_topk > 0:
                extra_num_pages = param.extra_num_pages or (
                    math.ceil(param.extra_topk / param.extra_page_block_size) + 4
                )
                extra_k_cache = generate_model1_fp8_kv_cache(
                    extra_num_pages,
                    param.extra_page_block_size,
                    h_kv,
                    device=device,
                )
                extra_indices = torch.randint(
                    0,
                    extra_num_pages * param.extra_page_block_size,
                    (batch, 1, param.extra_topk),
                    dtype=torch.int32,
                    device=device,
                )
                kwargs["extra_k_cache"] = extra_k_cache
                kwargs["extra_indices_in_kvcache"] = extra_indices
                kwargs["extra_topk_length"] = torch.randint(
                    1,
                    param.extra_topk + 1,
                    (batch,),
                    dtype=torch.int32,
                    device=device,
                )

            if param.use_out:
                kwargs["out"] = torch.empty(
                    batch, 1, h_q, d_v, dtype=dtype, device=device
                )

            block_table = None
            cache_seqlens = None
        else:
            seqlen = param.seqlen
            max_pages_per_seq = math.ceil(seqlen / page_block_size) + 4
            total_pages = batch * max_pages_per_seq
            k_cache = (
                torch.randn(
                    total_pages, page_block_size, h_kv, d_qk, dtype=dtype, device=device
                )
                * 0.1
            )
            block_table = torch.arange(
                total_pages, dtype=torch.int32, device=device
            ).view(batch, max_pages_per_seq)
            cache_seqlens = torch.full(
                (batch,), seqlen, dtype=torch.int32, device=device
            )
            cache_seqlens[0] = max(seqlen // 2, 1)
            if batch > 1:
                cache_seqlens[-1] = min(
                    seqlen + page_block_size, total_pages * page_block_size
                )
            kwargs["causal"] = param.causal

        yield (q, k_cache, block_table, cache_seqlens, d_v, kwargs)


@pytest.mark.flash_mla_with_kvcache
@pytest.mark.skipif(not HAS_CUDA_FLASHMLA, reason="vLLM FlashMLA not installed")
def test_flash_mla_with_kvcache():
    print(f"FlashMLA baseline: {CUDA_FLASHMLA_SOURCE}")
    print(f"FlashMLA candidate: {triton_flash_mla.__module__}")
    print(
        f"FlashMLA compiler: triton={base.triton.__version__}, "
        f"AMDGCN_USE_BUFFER_OPS={os.environ.get('AMDGCN_USE_BUFFER_OPS', 'default')}"
    )
    bench = FlashMLAWithKVCacheBenchmark()
    bench.run()
