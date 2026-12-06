import numpy as np


def zscore_normalize(segment):
    """
    Z-score normalization for a single ECG beat.

    Parameters
    ----------
    segment : ndarray
        ECG beat

    Returns
    -------
    ndarray
        Normalized beat
    """

    segment = np.asarray(segment, dtype=np.float32)

    mean = np.mean(segment)
    std = np.std(segment)

    if std < 1e-8:
        return segment - mean

    return (segment - mean) / std