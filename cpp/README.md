# C++ streaming USV detector

A C++17 port of the streaming detector in `usv_pipeline/live.py`. It runs the same steps on
audio that arrives in small blocks (typically 10 ms):

1. Scale samples to 16-bit integers, as `get_env` does.
2. Band-pass filter (3rd-order Butterworth, run forwards and backwards like `scipy.signal.filtfilt`).
3. Amplitude envelope with the Hilbert transform (FFT based, like `scipy.signal.hilbert`).
4. Smooth the envelope below 500 Hz, keep one value per millisecond, take its slope.
5. Onsets (slope jumps after a quiet window), offsets (level drops before a quiet window),
   and pairing with an amplitude check, as in `get_onsets`, `get_offsets` and `verify_usv`.
6. Frames of 1 s with a 50% hop, a 0.2 s guard zone at the end of each frame, and duplicate
   suppression, as in `StreamingUSVDetector`.

The filter coefficients, `filtfilt` output and Hilbert envelope are checked against values
printed by scipy in `tests/test_dsp.cpp`. The streaming tests use the same synthetic recording
layout as `tests/test_live.py`.

## Layout

```
include/usv/dsp.hpp        filter design, zero-phase filtering, FFT, envelope extraction
include/usv/detector.hpp   onset/offset/pairing steps and the StreamingDetector class
include/usv/params.hpp     reading and validating the parameter JSON files (default_params/)
src/                       implementations
tools/usv_detect.cpp       command-line detector (the counterpart of `python -m usv_pipeline.live`)
tests/                     GoogleTest unit tests on synthetic audio
```

## Build and test (Linux)

Needs CMake 3.16+ and a C++17 compiler (GCC or Clang). GoogleTest and nlohmann/json are
downloaded by CMake (`FetchContent`) the first time you configure.

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build --parallel
ctest --test-dir cpp/build --output-on-failure
```

## Usage

```cpp
#include "usv/detector.hpp"

usv::DetectorSettings settings;            // 250 kHz, 20-30 kHz band, 30 ms window
usv::Thresholds thresholds = usv::calibrateThresholds(
    calibration.data(), calibration.size(), settings.sampleRate,
    settings.freqLowHz, settings.freqHighHz, 1.0, 0.5, 1.5);  // on/off/amp std multipliers
settings.onThreshold = thresholds.on;
settings.offThreshold = thresholds.off;
settings.ampThreshold = thresholds.amp;

usv::StreamingDetector detector(settings);
std::vector<usv::DetectedCall> calls;
calls.reserve(64);
detector.feed(block.data(), block.size(), calls);  // call for every incoming block
detector.flush(calls);                             // at the end of the stream
```

All working buffers are allocated in the constructor, so `feed()` never allocates
(`tests/test_allocation.cpp` checks this). Only `flush()` may allocate, because the final
partial frame has a different length than the regular frames.

## Command line

`usv_detect` reads the same parameter files as the Python detector, with the same checks (every
problem is listed at once, and a band above the Nyquist frequency is rejected). It uses exported
thresholds when the file has them, and otherwise calibrates on the first `--calibration-seconds`
of audio, like `run_live`. Calls are printed as `start,stop` in seconds.

Input is raw mono float32 samples (`audio.astype(np.float32).tofile(path)` in numpy). To convert
the first channel of a WAV file:

```bash
python -c "import soundfile as sf; sf.read('in.wav', dtype='float32', always_2d=True)[0][:, 0].tofile('out.f32')"
cpp/build/usv_detect out.f32 --fs 250000 --params default_params/25kHz_with_trial_starts.json
```

## Parity with the Python detector

`tests/test_cpp_parity.py` (in the repository's Python test suite) streams the same synthetic
recording through `run_live` and `usv_detect`, in 10 ms and 3 ms blocks, with calibrated and with
exported thresholds. Both must report the same number of calls, with every start and stop within
1 ms (one sample of the 1 kHz envelope). CI builds `usv_detect` and runs it with
`USV_REQUIRE_CPP=1`, so a missing binary fails instead of skipping.

```bash
cmake --build cpp/build --target usv_detect
USV_REQUIRE_CPP=1 pytest tests/test_cpp_parity.py
```

## Benchmark

```bash
python -m scripts.benchmark_detectors --seconds 60 --output benchmark_results.json
```

Times each detector's `feed()` on every 10 ms block of a synthetic recording and writes latency
percentiles, throughput (seconds of audio per second of compute) and a description of the
machine to the output file. Two kinds of block show up: most only copy samples into the buffer,
and one in 50 also analyzes a full 1 s frame, so look at the median and the p99 separately.

On the machine this was first run on, the C++ copy-only blocks were far faster than Python's
(whose buffer is re-concatenated on every block), but frame blocks were slower: the hand-written
FFT in `dsp.cpp` takes about three times as long as numpy's on a 250,000-point frame, and each
frame needs two. A faster FFT is the next optimization; rerun the benchmark to measure it.

## Differences from the Python version

- Samples at or beyond full scale are clamped to the int16 range. numpy's conversion overflows
  instead (for example 1.0 becomes -32768), which flips the sign of clipped samples.
- Frame start times are counted in samples rather than by adding up floating-point hop durations.
- `usv_detect` reads raw float32 audio rather than WAV files, and has no microphone input.
