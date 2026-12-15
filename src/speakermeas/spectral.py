"""Spectra, framing, overlap-add and a perfect-reconstruction STFT."""

from __future__ import annotations

import numpy as np
import scipy.signal

__all__ = ["spectrum", "frame", "overlap_add", "stft", "istft"]


def spectrum(
    x: np.ndarray, fs: float, n_fft: int | None = None, window: str | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """One-sided complex spectrum of a real signal.

    Returns:
        Frequencies in Hz and the complex rFFT (not normalized).
    """
    x = np.asarray(x, dtype=float)
    if window is not None:
        x = x * scipy.signal.get_window(window, len(x))
    n = n_fft or len(x)
    return np.fft.rfftfreq(n, 1 / fs), np.fft.rfft(x, n)


def frame(x: np.ndarray, frame_length: int, hop: int) -> np.ndarray:
    """Split a signal into overlapping frames.

    The signal is zero-padded at the end so that every sample belongs to a
    frame. Returns an array of shape ``(n_frames, frame_length)``.
    """
    if hop <= 0 or frame_length <= 0:
        raise ValueError("frame_length and hop must be positive")
    x = np.asarray(x, dtype=float)
    n_frames = max(1, int(np.ceil(max(len(x) - frame_length, 0) / hop)) + 1)
    padded = np.pad(x, (0, (n_frames - 1) * hop + frame_length - len(x)))
    idx = np.arange(frame_length)[None, :] + hop * np.arange(n_frames)[:, None]
    return padded[idx]


def overlap_add(frames: np.ndarray, hop: int) -> np.ndarray:
    """Rebuild a signal from frames of shape ``(n_frames, frame_length)``."""
    n_frames, frame_length = frames.shape
    out = np.zeros((n_frames - 1) * hop + frame_length)
    for i, f in enumerate(frames):
        out[i * hop : i * hop + frame_length] += f
    return out


def _sqrt_hann(n: int) -> np.ndarray:
    return np.sqrt(scipy.signal.get_window("hann", n, fftbins=True))


def stft(x: np.ndarray, n_fft: int = 2048, hop: int | None = None) -> np.ndarray:
    """Short-time Fourier transform with a square-root Hann window.

    The signal is padded by ``n_fft - hop`` samples at the start so that the
    first samples are reconstructed exactly by :func:`istft`.

    Returns:
        Complex array of shape ``(n_frames, n_fft // 2 + 1)``.
    """
    hop = hop or n_fft // 2
    x = np.pad(np.asarray(x, dtype=float), (n_fft - hop, 0))
    return np.fft.rfft(frame(x, n_fft, hop) * _sqrt_hann(n_fft), axis=1)


def istft(spec: np.ndarray, n_fft: int = 2048, hop: int | None = None, length: int | None = None):
    """Inverse of :func:`stft` (weighted overlap-add).

    Args:
        spec: STFT as returned by :func:`stft`.
        n_fft: FFT size used for the analysis.
        hop: Hop size used for the analysis.
        length: Length of the original signal, to trim the padding.
    """
    hop = hop or n_fft // 2
    window = _sqrt_hann(n_fft)
    frames = np.fft.irfft(spec, n_fft, axis=1) * window
    y = overlap_add(frames, hop)
    norm = overlap_add(np.tile(window**2, (len(spec), 1)), hop)
    y = np.divide(y, norm, out=np.zeros_like(y), where=norm > 1e-8)
    y = y[n_fft - hop :]
    return y[:length] if length is not None else y
