"""Tests for the 5-beep alignment signal: the shared beep-train search, audio beep detection on
synthetic recordings, EVT32 parsing from CSV exports, and the clock offset between the two.
"""

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from usv_pipeline import sync
from usv_pipeline.detect_beeps import detect_alignment_beeps_onset, find_beep_onsets
from usv_pipeline.evt32_detector import find_alignment_beeps_in_csv, load_evt32_events
from usv_pipeline.sync import clock_offset, find_beep_train

SPACING = 0.254
FS = 16_000


def beep_times(first, spacing=SPACING, n=5):
    return first + spacing * np.arange(n)


# --- find_beep_train -------------------------------------------------------------------------

def test_finds_exact_train():
    np.testing.assert_allclose(find_beep_train(beep_times(3.0)), beep_times(3.0))


def test_skips_unrelated_events_between_beeps():
    # A noise onset or a different marker landing mid-train must not break it.
    times = np.concatenate([beep_times(3.0), [1.0, 3.1, 3.4, 3.9, 8.0]])
    np.testing.assert_allclose(find_beep_train(times), beep_times(3.0))


def test_accepts_jitter_inside_tolerance_and_rejects_outside():
    jittered = beep_times(3.0) + np.array([0, 0.004, -0.003, 0.006, 0.002])
    np.testing.assert_allclose(find_beep_train(jittered), np.sort(jittered))

    one_late = beep_times(3.0)
    one_late[2] += 0.015
    assert find_beep_train(one_late) is None


def test_needs_all_five_beeps():
    assert find_beep_train(beep_times(3.0, n=4)) is None
    assert find_beep_train([]) is None


def test_prefers_the_most_regular_train_then_the_earliest():
    sloppy = beep_times(2.0) + np.array([0, 0.008, 0.0, 0.008, 0.0])
    clean = beep_times(20.0)
    np.testing.assert_allclose(find_beep_train(np.concatenate([sloppy, clean])), clean)
    np.testing.assert_allclose(find_beep_train(np.concatenate([clean, beep_times(40.0)])), clean)


def test_input_order_does_not_matter():
    shuffled = np.random.default_rng(0).permutation(beep_times(5.0))
    np.testing.assert_allclose(find_beep_train(shuffled), beep_times(5.0))


# --- clock_offset ----------------------------------------------------------------------------

def test_recovers_known_offset():
    events = beep_times(12.0)
    offset, residuals = clock_offset(events + 41.25, events)
    assert offset == pytest.approx(41.25)
    np.testing.assert_allclose(residuals, 0, atol=1e-9)


def test_rejects_mismatched_or_inconsistent_trains():
    events = beep_times(12.0)
    with pytest.raises(ValueError, match="same number"):
        clock_offset(events[:4], events)
    shifted = events + 41.25
    shifted[4] += 0.02  # one beep matched to the wrong event
    with pytest.raises(ValueError, match="disagree"):
        clock_offset(shifted, events)


# --- audio beeps -----------------------------------------------------------------------------

def make_recording(first_beep, duration=40.0, decoys=(8.0, 8.6), seed=0):
    """Noise with five 50 ms, 2.65 kHz beeps plus louder in-band bursts at the wrong spacing."""
    rng = np.random.default_rng(seed)
    audio = rng.normal(0, 0.005, int(duration * FS))
    burst = np.sin(2 * np.pi * 2650 * np.arange(int(0.05 * FS)) / FS)
    for t, amplitude in [(t, 0.3) for t in beep_times(first_beep)] + [(t, 0.4) for t in decoys]:
        start = int(t * FS)
        audio[start:start + len(burst)] += amplitude * burst
    return audio


def test_finds_beep_onsets_among_decoys():
    audio = make_recording(first_beep=21.3)
    onsets, _ = find_beep_onsets(audio, FS)
    beeps = find_beep_train(onsets)
    assert beeps is not None
    # filtfilt is zero-phase, so the envelope can start rising a little before the true onset.
    np.testing.assert_allclose(beeps, beep_times(21.3), atol=0.005)
    np.testing.assert_allclose(np.diff(beeps), SPACING, atol=0.001)


def test_detects_beeps_in_a_stereo_wav_and_writes_labels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mono = make_recording(first_beep=15.0)
    sf.write(tmp_path / "session.wav", np.column_stack([mono, mono]), FS)

    beeps = detect_alignment_beeps_onset(str(tmp_path / "session.wav"))

    assert len(beeps) == 5
    labels = (tmp_path / "session_onset_labels.txt").read_text().splitlines()
    assert [line.split("\t")[2] for line in labels] == [f"Beep_{i}_onset" for i in range(1, 6)]
    assert float(labels[0].split("\t")[0]) == pytest.approx(beeps[0], abs=1e-6)
    assert not list(tmp_path.glob("*.png"))  # plotting is opt-in


def test_reports_failure_when_no_beep_train(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sf.write(tmp_path / "quiet.wav", make_recording(first_beep=15.0)[: int(10 * FS)], FS)
    assert detect_alignment_beeps_onset(str(tmp_path / "quiet.wav")) == []


# --- EVT32 CSV -------------------------------------------------------------------------------

def write_events(path, rows, header=None):
    """rows: (event_type, time) pairs written in the export's 5+ column layout."""
    lines = ([header] if header else []) + [f"{event},1,0,0,{time},0" for event, time in rows]
    path.write_text("\n".join(lines) + "\n")


def test_parses_numeric_times_even_with_a_text_row(tmp_path):
    # Beeps straddle 10 s: sorted as text, "10.054" < "9.8" and the train falls apart.
    beeps = beep_times(9.8)
    rows = [("Frame Marker", 0.5)] + [(" EVT32", t) for t in beeps] + [("EVT32", 2.0), ("EVT32", 10.1)]
    write_events(tmp_path / "events.csv", rows, header="Event,Ch,A,B,Timestamp,Flag")

    events = load_evt32_events(tmp_path / "events.csv")
    np.testing.assert_allclose(events[4], sorted([2.0, 10.1, *beeps]))

    result = find_alignment_beeps_in_csv(tmp_path / "events.csv", output_dir=tmp_path)
    np.testing.assert_allclose(result["Timestamp_Seconds"], beeps)
    assert result["Beep_Label"].tolist() == [f"Beep_{i}" for i in range(1, 6)]
    saved = pd.read_excel(tmp_path / "events_alignment_beeps.xlsx")
    np.testing.assert_allclose(saved["Timestamp_Seconds"], beeps)


def test_returns_none_without_a_beep_train(tmp_path):
    write_events(tmp_path / "events.csv", [("EVT32", t) for t in (1.0, 2.0, 3.0, 4.0, 5.0)])
    assert find_alignment_beeps_in_csv(tmp_path / "events.csv", output_dir=tmp_path) is None


# --- end to end ------------------------------------------------------------------------------

def test_sync_cli_prints_clock_offset(tmp_path, capsys):
    sf.write(tmp_path / "session.wav", make_recording(first_beep=18.0), FS)
    # The behavioral clock started 6.5 s after the audio clock.
    write_events(tmp_path / "events.csv", [("EVT32", t) for t in beep_times(18.0 - 6.5)])

    assert sync.main([str(tmp_path / "session.wav"), str(tmp_path / "events.csv")]) == 0

    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("Clock offset"))
    offset = float(line.split("event_time")[1].split()[0])
    assert offset == pytest.approx(6.5, abs=0.005)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["events.csv", "session.wav"]  # no side files


def test_sync_cli_fails_cleanly_without_event_beeps(tmp_path, capsys):
    sf.write(tmp_path / "session.wav", make_recording(first_beep=18.0), FS)
    write_events(tmp_path / "events.csv", [("EVT32", 1.0), ("EVT32", 2.0)])

    assert sync.main([str(tmp_path / "session.wav"), str(tmp_path / "events.csv")]) == 1
    assert "no 5-beep alignment train found in the event CSV" in capsys.readouterr().err
