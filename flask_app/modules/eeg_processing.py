"""EEG loading and preprocessing utilities."""
import numpy as np
from scipy.signal import butter, filtfilt
import mne
import warnings

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")


def load_edf(file_path):
    """Load an .edf file and return raw signal array (channels x samples) and sfreq."""
    raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
    data = raw.get_data()  # (n_channels, n_samples) in volts
    sfreq = float(raw.info["sfreq"])
    ch_names = raw.ch_names
    return data, sfreq, ch_names


def bandpass_filter(data, sfreq, low=0.5, high=40.0, order=4):
    """Apply a Butterworth bandpass filter to each channel."""
    nyq = 0.5 * sfreq
    low_n = low / nyq
    high_n = min(high / nyq, 0.99)
    b, a = butter(order, [low_n, high_n], btype="band")
    filtered = filtfilt(b, a, data, axis=-1)
    return filtered


def normalize(data):
    """Z-score normalize each channel."""
    mean = data.mean(axis=-1, keepdims=True)
    std = data.std(axis=-1, keepdims=True) + 1e-8
    return (data - mean) / std


def segment(data, sfreq, window_sec=5.0):
    """Segment signal into fixed-size windows.

    Returns array shape (n_windows, n_channels, win_samples).
    """
    win = int(window_sec * sfreq)
    n_channels, n_samples = data.shape
    n_windows = n_samples // win
    if n_windows == 0:
        return np.empty((0, n_channels, win))
    trimmed = data[:, : n_windows * win]
    segs = trimmed.reshape(n_channels, n_windows, win).transpose(1, 0, 2)
    return segs


def preprocess_file(file_path, window_sec=5.0, max_seconds=120):
    """Full preprocessing pipeline for an uploaded EDF file.

    Limits processing to ``max_seconds`` to keep memory low in Replit.
    Returns dict with segments, sfreq, channel names, and a preview waveform.
    """
    data, sfreq, ch_names = load_edf(file_path)
    max_samples = int(max_seconds * sfreq)
    if data.shape[1] > max_samples:
        data = data[:, :max_samples]

    filtered = bandpass_filter(data, sfreq)
    normed = normalize(filtered)
    segments = segment(normed, sfreq, window_sec=window_sec)

    # Build a downsampled preview from the first channel for charting.
    preview_channel = filtered[0]
    target_points = 800
    step = max(1, len(preview_channel) // target_points)
    preview = preview_channel[::step][:target_points].tolist()

    return {
        "segments": segments,
        "sfreq": sfreq,
        "ch_names": ch_names,
        "preview": preview,
        "duration_sec": data.shape[1] / sfreq,
        "n_channels": data.shape[0],
    }
