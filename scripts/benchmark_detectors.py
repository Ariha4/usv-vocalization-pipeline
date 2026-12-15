"""Per-block latency and throughput of the Python and C++ streaming detectors.

Both detectors get the same synthetic recording (noise plus a 25 kHz call every 0.7 s) in
10 ms blocks, with exported thresholds so no time goes to calibration. Only the detector's
feed() call is timed, once per block: file reading, block slicing and flush() are not.
Most blocks only copy samples into the buffer; every 50th (each 0.5 s hop) also analyzes a
full 1 s frame, so the median and the tail describe very different work.

    cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build
    python -m scripts.benchmark_detectors --seconds 60 --output benchmark_results.json

Results are written to --output as JSON, together with a description of the machine.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from usv_pipeline.live import StreamingUSVDetector

FS = 250_000
BLOCK_SECONDS = 0.01
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIN = REPO_ROOT / "cpp" / "build" / "usv_detect"


def make_recording(seconds, seed=0):
    rng = np.random.default_rng(seed)
    audio = rng.normal(0, 0.01, int(seconds * FS))
    call_times = np.arange(16_000) / FS   # 64 ms calls
    for start in np.arange(0.5, seconds - 0.1, 0.7):
        first = int(start * FS)
        audio[first:first + len(call_times)] += 0.3 * np.sin(2 * np.pi * 25_000 * call_times)
    return audio.astype(np.float32)


def summarize(block_nanoseconds, audio_seconds):
    """Latency percentiles in microseconds, and throughput as seconds of audio per second of compute."""
    latencies_us = np.asarray(block_nanoseconds, dtype=np.float64) / 1000
    total_seconds = latencies_us.sum() / 1e6
    return {
        "blocks": int(len(latencies_us)),
        "mean_us": float(latencies_us.mean()),
        "median_us": float(np.median(latencies_us)),
        "p99_us": float(np.percentile(latencies_us, 99)),
        "max_us": float(latencies_us.max()),
        "total_feed_seconds": float(total_seconds),
        "realtime_factor": float(audio_seconds / total_seconds),
    }


def benchmark_python(audio, params):
    detector = StreamingUSVDetector.from_exported_params(FS, params)
    block_size = int(FS * BLOCK_SECONDS)
    timings = []
    for first in range(0, len(audio), block_size):
        block = audio[first:first + block_size]
        started = time.perf_counter_ns()
        detector.feed(block)
        timings.append(time.perf_counter_ns() - started)
    detector.flush()   # not timed, as in usv_detect
    return timings, len(detector.reported_calls)


def benchmark_cpp(audio_path, params_path, detect_bin, work_dir):
    timings_path = Path(work_dir) / "cpp_timings.txt"
    result = subprocess.run(
        [str(detect_bin), str(audio_path), "--fs", str(FS), "--params", str(params_path),
         "--block-ms", str(BLOCK_SECONDS * 1000), "--timings", str(timings_path)],
        capture_output=True, text=True, check=True,
    )
    timings = [int(line) for line in timings_path.read_text().split()]
    return timings, len(result.stdout.split())


def describe_machine(detect_bin):
    cpu = platform.processor() or "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    build = {}   # CMAKE_CXX_COMPILER and CMAKE_BUILD_TYPE from the build's CMake cache
    cache = Path(detect_bin).parent / "CMakeCache.txt"
    if cache.exists():
        for line in cache.read_text().splitlines():
            if line.startswith(("CMAKE_CXX_COMPILER:", "CMAKE_BUILD_TYPE:")):
                key, value = line.split("=", 1)
                build[key.split(":")[0]] = value
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "os": platform.platform(),
            "python": platform.python_version(), "numpy": np.__version__,
            "cxx_compiler": build.get("CMAKE_CXX_COMPILER", "unknown"),
            "cxx_build_type": build.get("CMAKE_BUILD_TYPE", "unknown")}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seconds", type=float, default=60.0, help="length of the synthetic recording")
    parser.add_argument("--output", default="benchmark_results.json")
    parser.add_argument("--detect-bin", default=str(DEFAULT_BIN), help="path to the built usv_detect")
    args = parser.parse_args()

    audio = make_recording(args.seconds)
    reference = StreamingUSVDetector.from_calibration(audio[: 5 * FS], FS, {
        "freq_range": [20000, 30000], "window_size": 30,
        "on_std_multiplier": 1, "off_std_multiplier": 0.5, "amp_std_multiplier": 1.5})
    params = {"freq_range": [20000, 30000], "window_size": 30,
              "onset_params": {"on_thresh": reference.on_thresh},
              "offset_params": {"off_thresh": reference.off_thresh}, "amp_thresh": reference.amp_thresh}

    with tempfile.TemporaryDirectory() as work_dir:
        audio_path = Path(work_dir) / "recording.f32"
        audio.tofile(audio_path)
        params_path = Path(work_dir) / "params.json"
        params_path.write_text(json.dumps(params))
        python_timings, python_calls = benchmark_python(audio, params)
        cpp_timings, cpp_calls = benchmark_cpp(audio_path, params_path, args.detect_bin, work_dir)

    results = {
        "audio_seconds": args.seconds, "sample_rate": FS, "block_ms": BLOCK_SECONDS * 1000,
        "machine": describe_machine(args.detect_bin),
        "python": {**summarize(python_timings, args.seconds), "calls": python_calls},
        "cpp": {**summarize(cpp_timings, args.seconds), "calls": cpp_calls},
    }
    Path(args.output).write_text(json.dumps(results, indent=2) + "\n")

    print(f"{args.seconds:g} s of audio in {len(python_timings)} blocks of {BLOCK_SECONDS * 1000:g} ms "
          f"on {results['machine']['cpu']}")
    print(f"{'':8}{'median':>10}{'p99':>10}{'max':>10}  (us per block){'realtime x':>14}")
    for name in ("python", "cpp"):
        row = results[name]
        print(f"{name:8}{row['median_us']:10.1f}{row['p99_us']:10.1f}{row['max_us']:10.1f}"
              f"{'':16}{row['realtime_factor']:12.1f}")
    print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
