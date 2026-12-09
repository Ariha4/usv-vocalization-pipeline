#!/usr/bin/env python3
"""
Find the 5-beep alignment signal in a session recording.

The behavioral rig plays five ~2.65 kHz tones 254 ms apart at the start of each session. This
module bandpass-filters the first two minutes of audio around that tone, finds envelope onsets,
and picks out the beep train (see usv_pipeline.sync for the shared search and clock offset).
"""

import argparse
import os
import sys

import numpy as np
import soundfile as sf
from scipy import signal

from usv_pipeline.sync import BEEP_COUNT, BEEP_SPACING_S, find_beep_train

BEEP_BAND_HZ = (2500, 2800)
ALIGNMENT_WINDOW_S = 120


def butterworth_hilbert_filter(data, fs, band):
    """
    Apply a Butterworth bandpass filter and Hilbert transform to the input data.
    
    Parameters:
    - data: 1D numpy array of the signal to be filtered.
    - fs: Sampling frequency of the signal.
    - band: Tuple (low_freq, high_freq) specifying the frequency band for the filter.
    
    Returns:
    - filtered: The bandpass filtered signal.
    - amplitude_envelope: The amplitude envelope of the filtered signal.
    """
    data = np.asarray(data)
    
    nyq = 0.5 * fs
    low, high = band[0] / nyq, band[1] / nyq
    b, a = signal.butter(3, [low, high], btype='band')
    filtered = signal.filtfilt(b, a, data)
    
    analytic_signal = signal.hilbert(filtered)
    amplitude_envelope = np.abs(analytic_signal)
    
    return filtered, amplitude_envelope


def detect_onset(envelope, threshold, min_distance_samples):
    """Detect onset points where signal crosses threshold going upward."""
    above_threshold = envelope > threshold
    crossings = np.diff(above_threshold.astype(int))
    onset_indices = np.where(crossings == 1)[0] + 1
    
    if len(onset_indices) > 0:
        filtered_onsets = [onset_indices[0]]
        for onset in onset_indices[1:]:
            if onset - filtered_onsets[-1] >= min_distance_samples:
                filtered_onsets.append(onset)
        onset_indices = np.array(filtered_onsets)
    
    return onset_indices


def load_alignment_window(wav_file_path, seconds=ALIGNMENT_WINDOW_S):
    """Load the first ``seconds`` of a recording as mono float audio. Returns (audio, sample_rate)."""
    sample_rate = sf.info(wav_file_path).samplerate
    audio_data = sf.read(wav_file_path, frames=int(seconds * sample_rate))[0]
    if audio_data.ndim > 1:
        audio_data = np.mean(audio_data, axis=1)
    return audio_data, sample_rate


def find_beep_onsets(audio_data, sample_rate, band=BEEP_BAND_HZ, threshold_fraction=0.15, min_gap_s=0.1):
    """Return the times (s) where the beep-band envelope rises above ``threshold_fraction`` of its peak.

    Onsets closer than ``min_gap_s`` to the previous one are treated as the same beep.
    """
    _, envelope = butterworth_hilbert_filter(audio_data, sample_rate, band)
    threshold = threshold_fraction * np.max(envelope)
    onset_indices = detect_onset(envelope, threshold, int(min_gap_s * sample_rate))
    return onset_indices / sample_rate, envelope


def plot_beep_envelope(envelope, sample_rate, onset_times, beeps, plot_filename):
    """Save the beep-band envelope around the detected beep train, with onsets marked."""
    import matplotlib.pyplot as plt

    time_axis = np.arange(len(envelope)) / sample_rate
    onset_indices = np.round(np.asarray(onset_times) * sample_rate).astype(int)
    plt.figure(figsize=(14, 6))
    plt.plot(time_axis, envelope, color='blue', linewidth=0.5, label='Amplitude Envelope')
    plt.scatter(onset_times, envelope[onset_indices], color='green', s=200, zorder=5,
                marker='x', linewidths=3, label=f'Detected Onsets ({len(onset_times)})')
    if len(beeps) > 0:
        plt.xlim([beeps[0] - 0.5, beeps[-1] + 0.5])
    plt.xlabel('Time (seconds)', fontsize=12)
    plt.ylabel('Amplitude', fontsize=12)
    plt.title(f'Amplitude Envelope ({BEEP_BAND_HZ[0]}-{BEEP_BAND_HZ[1]} Hz Bandpass Filtered)', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
    plt.close()


def detect_alignment_beeps_onset(wav_file_path, output_label_file=None, plot=False):
    """Detect the 5 alignment beeps in the first 2 minutes of a recording.

    Writes an Audacity label file with one label per beep onset (and, with ``plot=True``, an
    envelope plot). Returns the beep onset times in seconds, or an empty list if not found.
    """
    print(f"Loading audio file: {wav_file_path}")
    audio_data, sample_rate = load_alignment_window(wav_file_path)
    print(f"Sample rate: {sample_rate} Hz, analyzing {len(audio_data) / sample_rate:.2f} s")
    print(f"Bandpass filter: {BEEP_BAND_HZ[0]}-{BEEP_BAND_HZ[1]} Hz")

    onset_times, envelope = find_beep_onsets(audio_data, sample_rate)
    print(f"Found {len(onset_times)} onset points")
    for i, onset in enumerate(onset_times[:20], 1):
        print(f"  Onset {i}: {onset:.6f}s ({int(onset // 60)}:{onset % 60:06.3f})")

    beeps = find_beep_train(onset_times)
    beeps = [] if beeps is None else list(beeps)

    if plot:
        plot_filename = os.path.splitext(os.path.basename(wav_file_path))[0] + "_envelope.png"
        plot_beep_envelope(envelope, sample_rate, onset_times, beeps, plot_filename)
        print(f"Plot saved: {plot_filename}")

    if not beeps:
        print(f"ERROR: Could not find {BEEP_COUNT} beeps spaced ~{BEEP_SPACING_S * 1000:.0f}ms apart")
        return []

    print("\nALIGNMENT BEEPS DETECTED (ONSETS):")
    spacings_ms = np.diff(beeps) * 1000
    for idx, beep_time in enumerate(beeps, 1):
        spacing_info = f" | Spacing: {spacings_ms[idx - 2]:.3f}ms" if idx > 1 else ""
        print(f"Beep_{idx}_onset: {beep_time:.6f}s{spacing_info}")
    print(f"Spacing mean {np.mean(spacings_ms):.3f}ms, "
          f"range {np.min(spacings_ms):.3f}-{np.max(spacings_ms):.3f}ms")

    if output_label_file is None:
        output_label_file = os.path.splitext(os.path.basename(wav_file_path))[0] + "_onset_labels.txt"
    labels = [{'start': t, 'end': t + 0.001, 'name': f"Beep_{i}_onset"} for i, t in enumerate(beeps, 1)]
    write_audacity_labels(labels, output_label_file)
    print(f"Audacity labels saved to: {output_label_file}")
    print(f"First beep onset: {beeps[0]:.6f} seconds")
    return beeps


def write_audacity_labels(labels, output_file):
    """Write labels to Audacity format."""
    with open(output_file, 'w') as f:
        for label in labels:
            f.write(f"{label['start']:.6f}\t{label['end']:.6f}\t{label['name']}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Detect the 5-beep alignment signal in a WAV file.")
    parser.add_argument("wav", help="session recording")
    parser.add_argument("labels", nargs="?", help="output Audacity label file (default: <wav>_onset_labels.txt)")
    parser.add_argument("--plot", action="store_true", help="also save an envelope plot around the beeps")
    args = parser.parse_args(argv)
    beeps = detect_alignment_beeps_onset(args.wav, args.labels, plot=args.plot)
    return 0 if beeps else 1


if __name__ == "__main__":
    sys.exit(main())
