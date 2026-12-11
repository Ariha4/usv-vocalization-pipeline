# usv-vocalization-pipeline

A signal-processing pipeline for automatically detecting ultrasonic vocalizations
(USVs) in rodent audio recordings, plus utilities for aligning behavioral event
markers (e.g. lever presses, trial starts) recorded on a separate acquisition
system to the audio timeline.

[![CI](https://github.com/Ariha4/usv-vocalization-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Ariha4/usv-vocalization-pipeline/actions/workflows/ci.yml)

Originally built for behavioral neuroscience research at the Neural Crossroads
Research Laboratory, where I self-identified the need for an automated USV
detection workflow (replacing fully manual review of hours-long recordings) and
built the pipeline independently.

**Note on data:** this repo contains the detection/analysis code only. Real
experiment recordings and session data are intentionally excluded (see
`USV_DATA/`) since they're unpublished lab research data, not code.

## What it does

Rodents (and other species) produce vocalizations well above the range of human
hearing. Manually reviewing hours of raw audio to find and time-stamp these
calls doesn't scale. This pipeline automates that:

1. **Bandpass filter + envelope extraction** — a Butterworth bandpass filter
   isolates the frequency band of interest (e.g. 20-30 kHz or 40-90 kHz calls),
   then a Hilbert transform extracts the signal's amplitude envelope.
2. **Adaptive thresholding** — onset/offset thresholds are computed per-recording
   from the statistics of quiet ("noise floor") segments, rather than using a
   single fixed threshold across all recordings.
3. **Onset/offset detection** — the envelope's derivative and amplitude are
   scanned to find call start and end times, with a configurable minimum
   quiet-window requirement to avoid false triggers.
4. **Pairing and filtering** — detected onsets/offsets are paired into candidate
   calls, filtered by minimum amplitude, and (for 25 kHz calls) filtered further
   by call duration and inter-call spacing.
5. **Feature extraction** — each detected call gets a feature vector (RMS,
   zero-crossing rate, spectral centroid/bandwidth/flatness/rolloff/contrast,
   pitch via YIN, mel spectrogram) for downstream classification/analysis.
6. **Cross-modal alignment** — a separate module detects a known 5-beep
   alignment signal (via bandpass+envelope onset detection on audio, or by
   parsing EVT32 event markers from a behavioral acquisition system's CSV
   export) so that behavioral event timestamps and audio timestamps can be
   synced to a shared clock.
7. **Trial alignment + rater workflow** — USVs are mapped to trial numbers and
   labeled relative to lever-press ("open") times; a CLI-driven rater setup
   flow supports multi-rater manual validation with per-rater tracking.

## Repo layout

```
usv_pipeline/
  usv_library.py    # core signal-processing functions (filtering, onset/
                     # offset detection, pairing, alignment, feature extraction)
  usv_class.py       # USV class: wraps a recording + params, runs the full
                       # detect -> extract -> export pipeline
  detect_beeps.py     # standalone alignment-beep detector (audio-based)
  evt32_detector.py   # standalone alignment-beep detector (CSV/EVT32-based)
  rater_setup.py       # CLI helpers for the manual-validation workflow
  live.py              # streaming detection from a replayed WAV or live input
  params.py            # loads + validates detection parameter JSON files
  sync.py              # beep-train search + audio-to-event clock offset (CLI)
cpp/                   # C++17 port of the streaming detector (CMake + GoogleTest, see cpp/README.md)
default_params/
  25kHz_with_trial_starts.json   # example tuned detection parameters
tests/
  test_filtering.py    # bandpass/envelope tests on synthetic tones
  test_detection.py     # onset/offset/pairing tests on synthetic envelopes
  test_trials.py         # trial-assignment / lever-press-latency tests
  test_live.py           # streaming detection tests on synthetic recordings
  test_params.py         # parameter-file validation tests
  test_alignment.py      # beep detection, EVT32 parsing and clock offset on synthetic data
```

## Getting started

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt

pytest -v      # run the test suite
ruff check .   # lint
```

## Testing approach

The core signal-processing and detection logic (filtering, onset/offset
detection, pairing, trial alignment) is tested with small, hand-constructed
synthetic signals — sine tones at known frequencies for the filter tests, and
short synthetic envelope arrays with known onset/offset points for the
detection tests. This keeps the test suite fast and dependency-free (no real
audio files needed) while still exercising the actual algorithms rather than
mocks.

## Live (streaming) detection

`usv_pipeline/live.py` runs the same detection steps on audio that arrives in small blocks,
and prints each call shortly after it ends instead of waiting for the whole recording.

- Audio is processed in 1 s frames that overlap by half, so a call cut off at the edge of one
  frame is seen whole in the next. Calls near a frame edge wait for the next frame, and a call
  is never reported twice.
- Thresholds come from a parameter file exported by an earlier offline run, or from a
  calibration window at the start of the stream (default 5 s), using the same
  mean + k * std rule as the offline pipeline.
- Calls are reported within about one frame (1 s) of ending.

```bash
# Replay a recording at real-time speed, as if it were coming from a microphone
python -m usv_pipeline.live session.wav --params default_params/25kHz_with_trial_starts.json \
    --realtime --labels session_live_labels.txt

# Live input (needs `pip install sounddevice` and an ultrasonic mic + interface at 192-250 kHz)
python -m usv_pipeline.live --mic --fs 250000 --params default_params/25kHz_with_trial_starts.json
```

A built-in laptop microphone samples at 44.1/48 kHz, which is too low to capture USVs, so the
file-replay mode is how the streaming path is tested. `tests/test_live.py` checks it on
synthetic recordings: every call is found exactly once (including calls that straddle frame
boundaries), results don't depend on block size, and calls are reported within one frame.

## Aligning audio with behavioral events

The behavioral rig plays five tones 254 ms apart at the start of each session and logs each one
as an EVT32 marker, while the ultrasonic microphone records the same tones. `usv_pipeline/sync.py`
finds that beep train in both streams and reports the offset between the two clocks:

```
$ python -m usv_pipeline.sync session.wav session_events.csv   # synthetic test recording
audio beeps (s): 17.999000, 18.253062, 18.507062, 18.761063, 19.015062
event CSV beeps (s): 11.500000, 11.754000, 12.008000, 12.262000, 12.516000

Clock offset: audio_time = event_time +6.499050 s
Per-beep residuals (ms): -0.05, +0.01, +0.01, +0.01, +0.01
```

- Both detectors share one search (`find_beep_train`): each beep must land within 10 ms of one
  spacing after the previous one, and unrelated events in between (a noise onset, another
  marker) are skipped instead of breaking the train.
- The offset is the mean of the five per-beep differences. If any pair is more than 5 ms from
  that mean (`--max-residual-ms`), the trains don't correspond and the command exits with an
  error rather than printing an offset that can't be trusted.
- The single-stream tools are still available: `python -m usv_pipeline.detect_beeps session.wav
  [labels.txt] [--plot]` writes Audacity labels for the audio beeps, and
  `python -m usv_pipeline.evt32_detector events.csv` writes the five EVT32 rows to Excel.

## Parameter files

Both the offline pipeline (`USV.set_default_params`) and the live CLI load parameter files through
`usv_pipeline/params.py`, which checks the whole file before any audio is processed and lists
every problem at once: missing keys, a `window_size` that isn't a whole number of milliseconds,
a `freq_range` whose upper edge is at or above the recording's Nyquist frequency (half the
sample rate), incomplete exported thresholds, or `call_duration` bounds out of order when
`twentyfive` is true.

```
$ python -m usv_pipeline.live laptop_recording.wav --params default_params/25kHz_with_trial_starts.json
error: Invalid detection parameters:
  - freq_range upper edge 30000 Hz must be below the Nyquist frequency (24000 Hz) for a 48000 Hz recording; use a higher sample rate or lower the band
```

## Known limitations / in-progress pieces

This is research code, and a few pieces are left as-is for transparency rather
than polished or removed:
- `usv_class.py` has a couple of methods marked `# IN PROGRESS` /
  `# NOT NEEDED FOR NOW` by the original author (threshold auto-optimization,
  a manual 25 kHz sorting workflow) that aren't part of the main pipeline path.
- Some helper functions assume a specific lab acquisition format (Plexon EVT32
  markers, a specific trial-starts CSV layout) and would need adaptation for a
  different setup.

## License

MIT — see [LICENSE](LICENSE).
