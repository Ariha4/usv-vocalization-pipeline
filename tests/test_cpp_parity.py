"""Parity between the Python streaming detector and the C++ port (cpp/).

Both detectors stream the same float32 samples in the same block size with the same parameter
file, and must report the same calls. Tolerance: the same number of calls, and each start and stop
within 1 ms of the other implementation's. Detection runs on a 1 kHz envelope, so 1 ms is one
envelope sample; it allows for the two implementations' floating-point results landing on
either side of a threshold or of a rounding boundary, and nothing larger.

The C++ binary is found at $USV_DETECT_BIN, or cpp/build/usv_detect after the build in
cpp/README.md. Without it these tests are skipped, unless USV_REQUIRE_CPP=1 (set in CI), in
which case they fail.
"""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from usv_pipeline.live import StreamingUSVDetector, run_live

FS = 250_000
TOLERANCE_SECONDS = 0.001
REPO_ROOT = Path(__file__).resolve().parent.parent
DETECT_BIN = Path(os.environ.get("USV_DETECT_BIN", REPO_ROOT / "cpp" / "build" / "usv_detect"))

CALIBRATION_PARAMS = {
    "freq_range": [20000, 30000],
    "window_size": 30,
    "on_std_multiplier": 1,
    "off_std_multiplier": 0.5,
    "amp_std_multiplier": 1.5,
    "twentyfive": True,
    "call_duration": [0.008, 0.15],
}

# (start, duration) in seconds. Calls straddle half-frame hops (2.48, 3.49, 8.49), end in a
# guard zone (4.75), fall inside the 5 s calibration window (1.2, 2.48, 3.49, 4.75), and two are
# outside call_duration (7.2 is too long, 9.3 too short) so the twentyfive filter is exercised.
CALLS = [(1.20, 0.05), (2.48, 0.06), (3.49, 0.04), (4.75, 0.05), (6.30, 0.08),
         (7.20, 0.20), (8.49, 0.03), (9.30, 0.006), (10.60, 0.12)]

pytestmark = pytest.mark.skipif(
    not DETECT_BIN.exists() and os.environ.get("USV_REQUIRE_CPP") != "1",
    reason=f"C++ detector not built ({DETECT_BIN}); see cpp/README.md",
)


def make_recording(duration=11.5, seed=3):
    rng = np.random.default_rng(seed)
    audio = rng.normal(0, 0.01, int(duration * FS))
    for start, length in CALLS:
        first = int(start * FS)
        sample_times = np.arange(int(length * FS)) / FS
        audio[first:first + len(sample_times)] += 0.3 * np.sin(2 * np.pi * 25_000 * sample_times)
    return audio.astype(np.float32)


def write_inputs(tmp_path, params):
    audio_path = tmp_path / "recording.f32"
    make_recording().tofile(audio_path)   # raw float32, the format usv_detect reads
    params_path = tmp_path / "params.json"
    params_path.write_text(json.dumps(params))
    return audio_path, params_path


def run_python(audio_path, params, block_ms, calibration_seconds=5.0):
    # Blocks of int(fs * block_duration) samples, as iter_wav_blocks yields them.
    audio = np.fromfile(audio_path, dtype=np.float32)
    block_size = int(FS * block_ms / 1000)
    blocks = ((audio[first:first + block_size], FS) for first in range(0, len(audio), block_size))
    return run_live(blocks, params, calibration_seconds, on_call=lambda message: None)


def run_cpp(audio_path, params_path, block_ms, calibration_seconds=5.0):
    result = subprocess.run(
        [str(DETECT_BIN), str(audio_path), "--fs", str(FS), "--params", str(params_path),
         "--block-ms", str(block_ms), "--calibration-seconds", str(calibration_seconds)],
        capture_output=True, text=True, check=True,
    )
    return [tuple(float(value) for value in line.split(",")) for line in result.stdout.split()]


def assert_same_calls(python_calls, cpp_calls):
    assert len(cpp_calls) == len(python_calls), f"python {python_calls}\ncpp    {cpp_calls}"
    for (py_start, py_stop), (cpp_start, cpp_stop) in zip(python_calls, cpp_calls):
        assert abs(py_start - cpp_start) <= TOLERANCE_SECONDS + 1e-9, (python_calls, cpp_calls)
        assert abs(py_stop - cpp_stop) <= TOLERANCE_SECONDS + 1e-9, (python_calls, cpp_calls)


@pytest.mark.parametrize("block_ms", [10, 3])
def test_calibrated_detection_matches(tmp_path, block_ms):
    audio_path, params_path = write_inputs(tmp_path, CALIBRATION_PARAMS)
    python_calls = run_python(audio_path, CALIBRATION_PARAMS, block_ms)

    # Guard against a vacuous pass: the Python detector must find the planted calls that
    # call_duration keeps (all but the 200 ms and 6 ms ones).
    assert len(python_calls) == len(CALLS) - 2
    assert_same_calls(python_calls, run_cpp(audio_path, params_path, block_ms))


def test_exported_thresholds_match(tmp_path):
    # Thresholds as an offline run would export them, so both sides skip calibration and the
    # comparison covers the frame logic alone.
    audio = make_recording()
    reference = StreamingUSVDetector.from_calibration(audio[: 2 * FS], FS, CALIBRATION_PARAMS)
    params = {
        "freq_range": [20000, 30000],
        "window_size": 30,
        "twentyfive": False,
        "onset_params": {"on_thresh": reference.on_thresh},
        "offset_params": {"off_thresh": reference.off_thresh},
        "amp_thresh": reference.amp_thresh,
    }
    audio_path, params_path = write_inputs(tmp_path, params)
    python_calls = run_python(audio_path, params, block_ms=10)

    assert len(python_calls) == len(CALLS)   # no call_duration filter: every planted call
    assert_same_calls(python_calls, run_cpp(audio_path, params_path, block_ms=10))


def test_invalid_params_are_rejected_by_both(tmp_path):
    params = dict(CALIBRATION_PARAMS, freq_range=[20000, 130000])   # above Nyquist at 250 kHz
    audio_path, params_path = write_inputs(tmp_path, params)
    with pytest.raises(ValueError, match="Nyquist"):
        run_python(audio_path, params, block_ms=10)
    result = subprocess.run([str(DETECT_BIN), str(audio_path), "--fs", str(FS), "--params", str(params_path)],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 1
    assert "Nyquist" in result.stderr
