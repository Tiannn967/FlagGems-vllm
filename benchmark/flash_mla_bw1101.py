"""Fixed-Graph, paired native/candidate measurements for the full replay set."""

import argparse
import hashlib
import json
import math
import statistics
import time
from importlib import metadata
from pathlib import Path

import torch
import yaml
from flash_mla.flash_mla_interface import flash_mla_with_kvcache as native_flash_mla
from flash_mla.flash_mla_interface import get_mla_metadata as native_get_metadata

import flaggems_vllm
from benchmark.flash_mla_replay import make_full_replay_input
from flaggems_vllm.ops.flash_mla_with_kvcache import get_mla_metadata


def capture(fn, calls, stream):
    graph = torch.cuda.CUDAGraph()
    last = None
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(calls):
            last = fn()
    return graph, last


def measure_pair(funcs, *, calls=16, replays=256, rounds=5):
    stream = torch.cuda.Stream()
    graphs, outputs = {}, {}
    samples = {side: [] for side in funcs}
    wall = {side: [] for side in funcs}
    with torch.cuda.stream(stream):
        for side, fn in funcs.items():
            fn()
        torch.cuda.synchronize()
        for side, fn in funcs.items():
            graphs[side], outputs[side] = capture(fn, calls, stream)
        for _ in range(20):
            for graph in graphs.values():
                graph.replay()
        torch.cuda.synchronize()
        for round_id in range(rounds):
            order = list(funcs)
            if round_id % 2:
                order.reverse()
            for side in order:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                before = time.perf_counter()
                start.record()
                for _ in range(replays):
                    graphs[side].replay()
                end.record()
                end.synchronize()
                samples[side].append(start.elapsed_time(end) / (calls * replays))
                wall[side].append(
                    (time.perf_counter() - before) * 1000 / (calls * replays)
                )
    for graph in graphs.values():
        graph.reset()
    return samples, wall


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--shape-file", default=None)
    parser.add_argument("--case", type=int, default=None)
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--replays", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    shape_file = args.shape_file or (
        root / "FlagTune/shape-config/"
        "DeepSeek-V4.1-Flash-Hygon-replay-all-c1-32-d500-t15-flashmla-full.yaml"
    )
    config = yaml.safe_load(Path(shape_file).read_text())["flash_mla_with_kvcache"]
    candidate_source = (
        root / "src/flaggems_vllm/runtime/backend/_hygon/ops/"
        "flash_mla_with_kvcache_model1.py"
    )
    records = []
    for index, shape in enumerate(config["shapes"]):
        if args.case is not None and index != args.case:
            continue
        q, cache, _, _, dv, kwargs = make_full_replay_input(shape, device="cuda")
        nmeta, _ = native_get_metadata()
        cmeta, _ = get_mla_metadata()
        funcs = {
            "native": lambda: native_flash_mla(
                q, cache, None, None, dv, nmeta, **kwargs
            ),
            "candidate": lambda: flaggems_vllm.flash_mla_with_kvcache(
                q, cache, None, None, dv, cmeta, **kwargs
            ),
        }
        expected, expected_lse = funcs["native"]()
        actual, actual_lse = funcs["candidate"]()
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.002)
        torch.testing.assert_close(actual_lse, expected_lse, rtol=5e-4, atol=5e-4)
        if cmeta.tile_scheduler_metadata is not None:
            schedule = cmeta.tile_scheduler_metadata.cpu().tolist()
            prefix = cmeta.num_splits.cpu().tolist()
        else:
            assert getattr(cmeta, "_bw1101_pipeline", None) in (
                "staged",
                "packed_main",
                "fused_main",
            )
            schedule = []
            prefix = list(range(shape[0] + 1))
        row = {
            "case_index": index,
            "shape": shape,
            "precision_passed": True,
            "out_max_error": (actual.float() - expected.float()).abs().max().item(),
            "lse_max_error": (actual_lse - expected_lse).abs().max().item(),
            "partitions": len(schedule),
            "active_partitions": sum(part[0] < shape[0] for part in schedule),
            "splits_per_request": [b - a for a, b in zip(prefix, prefix[1:])],
            "schedule_policy": getattr(cmeta, "_bw1101_schedule", "dynamic_lengths"),
            "cta_order": getattr(cmeta, "_bw1101_cta_order", "partition_then_head"),
            "combine_policy": getattr(cmeta, "_bw1101_combine", "launched"),
            "attention_kernel": getattr(cmeta, "_bw1101_kernel", "native_flow"),
        }
        geometry = getattr(cmeta, "_bw1101_config", None)
        if geometry is not None:
            row["geometry"] = geometry
            grid = getattr(cmeta, "_bw1101_attention_grid", None)
            row["attention_ctas"] = (
                math.prod(grid) if grid else len(schedule) * 64 // geometry[0]
            )
        if args.profile_only:
            for _ in range(5):
                funcs["candidate"]()
                funcs["native"]()
            torch.cuda.synchronize()
        else:
            samples, wall = measure_pair(
                funcs, calls=args.calls, replays=args.replays, rounds=args.rounds
            )
            n = statistics.median(samples["native"])
            c = statistics.median(samples["candidate"])
            row.update(
                native_ms=n,
                candidate_ms=c,
                speedup=n / c,
                conservative_speedup=min(samples["native"]) / max(samples["candidate"]),
                samples_ms=samples,
                wall_samples_ms=wall,
            )
            print(
                f"case={index} batch={shape[0]} extra_page={shape[11]} "
                f"native_us={n*1000:.3f} candidate_us={c*1000:.3f} "
                f"speedup={n/c:.4f} parts={row['active_partitions']}/{len(schedule)} "
                f"splits={row['splits_per_request']}",
                flush=True,
            )
        records.append(row)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "flagtree": metadata.version("flagtree"),
                "native": metadata.version("flash_mla"),
                "source_sha256": hashlib.sha256(
                    candidate_source.read_bytes()
                ).hexdigest(),
                "candidate_sources": {
                    str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [
                        candidate_source,
                        candidate_source.with_name(
                            "flash_mla_with_kvcache_native_flow.py"
                        ),
                        candidate_source.with_name("flash_mla_with_kvcache_blocked.py"),
                        candidate_source.with_name(
                            "flash_mla_with_kvcache_schedule.py"
                        ),
                        candidate_source.with_name(
                            "flash_mla_with_kvcache_fused_schedule.py"
                        ),
                        candidate_source.with_name(
                            "flash_mla_with_kvcache_resident.py"
                        ),
                        candidate_source.with_name(
                            "flash_mla_with_kvcache_raw_resident.py"
                        ),
                        candidate_source.with_name("flash_mla_with_kvcache_lastcta.py"),
                        candidate_source.with_name(
                            "flash_mla_with_kvcache_packed_pv.py"
                        ),
                        candidate_source.with_name("flash_mla_with_kvcache_onetile.py"),
                        candidate_source.with_name(
                            "flash_mla_with_kvcache_pipeline.py"
                        ),
                        candidate_source.with_name("flash_mla_with_kvcache_gluon.py"),
                        candidate_source.with_name("flash_mla_with_kvcache_bw1101.py"),
                        candidate_source.with_name("flash_mla_with_kvcache_staged.py"),
                        candidate_source.with_name(
                            "flash_mla_with_kvcache_fused_main.py"
                        ),
                        candidate_source.with_name("flash_mla_with_kvcache_main.py"),
                    ]
                    if p.is_file()
                },
                "protocol": {
                    "calls_per_graph": args.calls,
                    "replays": args.replays,
                    "interleaved_rounds": args.rounds,
                    "l2_flush": False,
                    "metadata": "reuse_per_configuration",
                },
                "cases": records,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
