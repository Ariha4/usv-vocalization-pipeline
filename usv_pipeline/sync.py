"""Put audio and behavioral event times on one clock using the 5-beep alignment signal.

At the start of a session the behavioral rig plays five tones ~254 ms apart and logs each one
as an EVT32 marker. The same tones are picked up by the ultrasonic microphone. Finding the beep
train in both streams gives five matched time pairs, and the offset between the two clocks is
the average difference between them.
"""

import numpy as np

BEEP_COUNT = 5
BEEP_SPACING_S = 0.254
SPACING_TOLERANCE_S = 0.010


def find_beep_train(times, n_beeps=BEEP_COUNT, spacing=BEEP_SPACING_S, tolerance=SPACING_TOLERANCE_S):
    """Find ``n_beeps`` events spaced ``spacing`` seconds apart within a list of event times.

    Unrelated events may fall between the beeps (a noise onset in the audio, another marker in the
    event log); they are skipped rather than breaking the train. Each beep must land within
    ``tolerance`` of one spacing after the previous beep. If several trains qualify, the one whose
    spacings are closest to ``spacing`` on average wins, with ties going to the earliest.

    Returns the beep times as a numpy array, or None if no train is found.
    """
    times = np.sort(np.asarray(times, dtype=float))
    best, best_error = None, np.inf
    for start in range(len(times)):
        train = [times[start]]
        for _ in range(n_beeps - 1):
            expected = train[-1] + spacing
            nearest = np.argmin(np.abs(times - expected))
            if abs(times[nearest] - expected) >= tolerance:
                break
            train.append(times[nearest])
        if len(train) < n_beeps:
            continue
        error = np.mean(np.abs(np.diff(train) - spacing))
        if error < best_error:
            best, best_error = np.array(train), error
    return best


def clock_offset(audio_beeps, event_beeps, max_residual=0.005):
    """Return ``(offset, residuals)`` such that ``audio_time = event_time + offset``.

    The offset is the mean of the per-beep differences. ``residuals`` is how far each pair sits
    from that mean; a large residual means the two beep trains don't actually correspond (e.g. a
    false detection in one stream) and the offset can't be trusted, so ValueError is raised.
    """
    audio_beeps = np.asarray(audio_beeps, dtype=float)
    event_beeps = np.asarray(event_beeps, dtype=float)
    if audio_beeps.shape != event_beeps.shape or audio_beeps.size == 0:
        raise ValueError(
            f"need the same number of beeps in both streams (audio: {audio_beeps.size}, "
            f"events: {event_beeps.size})"
        )
    differences = audio_beeps - event_beeps
    offset = float(np.mean(differences))
    residuals = differences - offset
    worst = float(np.max(np.abs(residuals)))
    if worst > max_residual:
        raise ValueError(
            f"beep trains disagree by up to {worst * 1000:.1f} ms after removing the offset "
            f"(limit {max_residual * 1000:.1f} ms); check both detections before aligning"
        )
    return offset, residuals
