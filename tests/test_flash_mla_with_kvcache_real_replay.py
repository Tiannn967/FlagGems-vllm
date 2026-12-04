# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""All 96 failure-selected real inference inputs against installed BW1101 MLA.

FLASH_MLA_REAL_SNAPSHOTS selects a trusted snapshot directory; an explicitly
selected incomplete dataset fails. FLASH_MLA_REAL_REPORT writes per-snapshot
native, candidate, and independent FP32 results, including local violations.
These correctness inputs do not replace the full-capacity 12-shape benchmark.
"""

import hashlib
import json
import os
import re
from importlib import metadata
from pathlib import Path

import pytest
import torch
import triton

import flaggems_vllm
from flaggems_vllm.ops.flash_mla_with_kvcache import get_mla_metadata

from .flash_mla_real_replay import error, fp32_saved_reference, make_input

try:
    from flash_mla.flash_mla_interface import flash_mla_with_kvcache as native
    from flash_mla.flash_mla_interface import get_mla_metadata as native_metadata
except ImportError:
    native = None

_EXPLICIT = os.environ.get("FLASH_MLA_REAL_SNAPSHOTS")
_SNAPSHOTS = Path(
    _EXPLICIT or "/worksapce/e2e-accuracy/20261202-1647/candidate/examples"
)
_PATHS = sorted(_SNAPSHOTS.glob("*.pt"))
_NAME = re.compile(r"rank([0-7])-B(8|16|24|32)-extra(0|128|256)-layer\d+\.pt")


@pytest.fixture(scope="module")
def real_replay_report():
    if not _PATHS and not _EXPLICIT:
        pytest.skip("real inference snapshots are not installed")
    assert len(_PATHS) == 96, f"expected all 96 snapshots in {_SNAPSHOTS}"
    coverage = []
    for path in _PATHS:
        match = _NAME.fullmatch(path.name)
        assert match is not None, f"unexpected snapshot name: {path.name}"
        coverage.append(tuple(map(int, match.groups())))
    expected = {
        (rank, batch, page)
        for rank in range(8)
        for batch in (8, 16, 24, 32)
        for page in (0, 128, 256)
    }
    assert len(set(coverage)) == 96 and set(coverage) == expected
    yield from _collect_report(_SNAPSHOTS, 96, "FLASH_MLA_REAL_REPORT")


def _collect_report(directory, count, report_env):
    if native is None or not torch.cuda.is_available():
        pytest.skip("installed native FlashMLA and GPU are required")
    if (
        flaggems_vllm.runtime.device.vendor_name != "hygon"
        or triton.runtime.driver.active.get_current_target().arch != "gfx938"
    ):
        pytest.skip("this real regression requires Hygon BW1101/gfx938")
    tiny = torch.tensor([1], dtype=torch.int32).view(torch.float32)
    was_flushing = (tiny * 1.0).view(torch.int32).item() == 0
    torch.set_flush_denormal(False)
    rows = []
    yield rows
    torch.set_flush_denormal(was_flushing)
    output = os.environ.get(report_env)
    if output:
        repo = Path(__file__).resolve().parents[1]
        source_dir = repo / "src/flaggems_vllm/runtime/backend/_hygon/ops"
        report = {
            "dataset": str(directory),
            "failure_selected": True,
            "expected_snapshots": count,
            "measured_snapshots": len(rows),
            "flagtree": metadata.version("flagtree"),
            "native": metadata.version("flash_mla"),
            "source_sha256": {
                str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(source_dir.glob("flash_mla_with_kvcache*.py"))
            },
            "rows": sorted(rows, key=lambda row: row["snapshot"]),
        }
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2) + "\n")


@pytest.mark.flash_mla_with_kvcache
@pytest.mark.parametrize(
    "snapshot",
    _PATHS or [None],
    ids=[p.stem for p in _PATHS] or ["snapshots-unavailable"],
)
def test_bw1101_real_flash_mla(snapshot, real_replay_report):
    _check_snapshot(snapshot, real_replay_report)


def _check_snapshot(snapshot, real_replay_report):
    page = int(_NAME.fullmatch(snapshot.name).group(3))
    # Trusted, locally recorded snapshots contain NumPy scalars as metadata.
    data = torch.load(snapshot, map_location="cpu", weights_only=False)
    args = make_input(data, page, "cuda:0")
    assert args["q"].shape[0] == int(_NAME.fullmatch(snapshot.name).group(2))
    meta, _ = native_metadata()
    expected, expected_lse = native(**args, tile_scheduler_metadata=meta)
    cmeta, _ = get_mla_metadata()
    actual, lse = flaggems_vllm.flash_mla_with_kvcache(
        **args, tile_scheduler_metadata=cmeta
    )
    assert getattr(cmeta, "_bw1101_pipeline", None) == "native_flow"
    n = data["real_rows"]
    before_cast, golden_lse = fp32_saved_reference(data, output_dtype=torch.float32)
    golden = before_cast.to(torch.bfloat16)
    row = {
        "snapshot": snapshot.name,
        "real_rows": n,
        "native_vs_saved": error(expected, data["expected"], n, rtol=0, atol=0),
        "native_lse_vs_saved": error(
            expected_lse, data["expected_lse"], n, rtol=0, atol=0
        ),
        "candidate_vs_native": error(actual, expected, n),
        "candidate_lse_vs_native": error(lse, expected_lse, n, rtol=5e-4, atol=5e-4),
        "candidate_vs_fp32": error(actual, golden, n, oracle=True),
        "native_vs_fp32": error(expected, golden, n, oracle=True),
        "candidate_vs_unrounded_fp32": error(actual, before_cast, n, oracle=True),
        "native_vs_unrounded_fp32": error(expected, before_cast, n, oracle=True),
        "candidate_lse_vs_fp32": error(lse, golden_lse, n, rtol=5e-4, atol=5e-4),
        "native_lse_vs_fp32": error(expected_lse, golden_lse, n, rtol=5e-4, atol=5e-4),
    }
    real_replay_report.append(row)
    for key in (
        "native_vs_saved",
        "native_lse_vs_saved",
        "candidate_vs_native",
        "candidate_lse_vs_native",
    ):
        assert row[key]["passes"], (snapshot.name, key, row[key])
    # Preserve the strict FP32 criterion. Record native violations separately;
    # a candidate must not lose a strict-oracle pass that native already has.
    for candidate_key, native_key in (
        ("candidate_vs_fp32", "native_vs_fp32"),
        ("candidate_lse_vs_fp32", "native_lse_vs_fp32"),
    ):
        if row[native_key]["passes"]:
            assert row[candidate_key]["passes"], (snapshot.name, row[candidate_key])


_LIVE_ENV = os.environ.get("FLASH_MLA_LIVE_SNAPSHOTS")
_LIVE_MANIFEST = json.loads(
    (
        Path(__file__).parent / "data/flash_mla_bw1101_first_turn_failures.json"
    ).read_text()
)


@pytest.fixture(scope="module")
def live_replay_report():
    if not _LIVE_ENV:
        pytest.skip("set FLASH_MLA_LIVE_SNAPSHOTS to the first-turn failure snapshots")
    directory = Path(_LIVE_ENV)
    assert set(p.name for p in directory.glob("*.pt")) == set(_LIVE_MANIFEST)
    yield from _collect_report(directory, len(_LIVE_MANIFEST), "FLASH_MLA_LIVE_REPORT")


@pytest.mark.flash_mla_with_kvcache
@pytest.mark.parametrize("name", sorted(_LIVE_MANIFEST) if _LIVE_ENV else [None])
def test_bw1101_first_turn_failure(name, live_replay_report):
    snapshot = Path(_LIVE_ENV) / name
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == _LIVE_MANIFEST[name]
    _check_snapshot(snapshot, live_replay_report)
