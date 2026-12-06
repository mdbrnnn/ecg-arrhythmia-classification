from scipy.signal import butter, filtfilt


def bandpass_filter(signal, fs, lowcut=0.5, highcut=40.0, order=4):
    """
    Apply a Butterworth band-pass filter to ECG signal.

    Parameters
    ----------
    signal : ndarray
        ECG signal
    fs : int or float
        Sampling frequency
    lowcut : float
        Low cutoff frequency
    highcut : float
        High cutoff frequency
    order : int
        Filter order

    Returns
    -------
    ndarray
        Filtered signal
    """

    nyquist = 0.5 * fs

    low = lowcut / nyquist
    high = highcut / nyquist

    b, a = butter(order, [low, high], btype="band")

    filtered = filtfilt(b, a, signal)

    return filtered