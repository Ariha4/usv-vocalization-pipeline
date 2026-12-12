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
src/                       implementations
tests/                     GoogleTest unit tests on synthetic audio
```

## Build and test (Linux)

Needs CMake 3.16+ and a C++17 compiler (GCC or Clang). GoogleTest is downloaded by CMake
(`FetchContent`) the first time you configure.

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

## Differences from the Python version

- Samples at or beyond full scale are clamped to the int16 range. numpy's conversion overflows
  instead (for example 1.0 becomes -32768), which flips the sign of clipped samples.
- Frame start times are counted in samples rather than by adding up floating-point hop durations.
- Loading the JSON parameter files and a parity test against the Python detector are not
  part of this first version.
