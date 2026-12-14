"""Tests for scripts/benchmark_detectors.py: the statistics, and one short end-to-end run."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts import benchmark_detectors as bench

DETECT_BIN = Path(os.environ.get("USV_DETECT_BIN", bench.DEFAULT_BIN))


def test_summarize_reports_percentiles_in_microseconds_and_realtime_factor():
    # 99 fast blocks of 1 us and one slow block of 1 ms, covering 1 s of audio.
    timings_ns = [1_000] * 99 + [1_000_000]
    summary = bench.summarize(timings_ns, audio_seconds=1.0)
    assert summary["blocks"] == 100
    assert summary["median_us"] == pytest.approx(1.0)
    assert summary["max_us"] == pytest.approx(1000.0)
    assert summary["mean_us"] == pytest.approx((99 + 1000) / 100)
    assert summary["total_feed_seconds"] == pytest.approx(1.099e-3)
    assert summary["realtime_factor"] == pytest.approx(1.0 / 1.099e-3)


def test_recording_has_calls_at_regular_intervals():
    audio = bench.make_recording(2.0)
    assert audio.dtype == np.float32 and len(audio) == 2 * bench.FS
    loud = np.abs(audio) > 0.1
    assert loud[int(0.52 * bench.FS)] or loud[int(0.52 * bench.FS) + 1]   # inside the call at 0.5 s
    assert not loud[: int(0.45 * bench.FS)].any()                          # noise only before it


@pytest.mark.skipif(not DETECT_BIN.exists(), reason="C++ detector not built; see cpp/README.md")
def test_end_to_end_run_writes_results(tmp_path, monkeypatch):
    output = tmp_path / "results.json"
    monkeypatch.setattr(sys, "argv", ["benchmark_detectors", "--seconds", "3", "--output", str(output),
                                      "--detect-bin", str(DETECT_BIN)])
    bench.main()

    results = json.loads(output.read_text())
    assert results["machine"]["cxx_build_type"] in ("Release", "unknown")
    for name in ("python", "cpp"):
        assert results[name]["blocks"] == 300
        assert results[name]["realtime_factor"] > 0
    # Calls at 0.5, 1.2, 1.9 and 2.6 s; both detectors must agree on how many they found.
    assert results["python"]["calls"] == results["cpp"]["calls"] == 4
