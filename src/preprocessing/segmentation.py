import numpy as np


def extract_beat(signal, r_peak, before=128, after=128):
    """
    Extract one ECG beat around an R peak.

    Parameters
    ----------
    signal : ndarray
    r_peak : int
    before : int
    after : int

    Returns
    -------
    ndarray or None
    """

    start = r_peak - before
    end = r_peak + after

    if start < 0:
        return None

    if end > len(signal):
        return None

    beat = signal[start:end]

    if len(beat) != before + after:
        return None

    return np.asarray(beat, dtype=np.float32)


