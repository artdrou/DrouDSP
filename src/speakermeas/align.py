"""Time alignment of recordings."""

from __future__ import annotations

import numpy as np
import scipy.signal

__all__ = ["estimate_lag", "shift"]


def estimate_lag(reference: np.ndarray, recording: np.ndarray) -> int:
    """Delay in samples of ``recording`` relative to ``reference``.

    A positive value means that ``recording`` arrives late. The estimate is
    the peak of the cross-correlation, computed with FFTs.
    """
    reference = np.asarray(reference, dtype=float)
    recording = np.asarray(recording, dtype=float)
    corr = scipy.signal.correlate(recording, reference, mode="full", method="fft")
    lags = scipy.signal.correlation_lags(len(recording), len(reference), mode="full")
    return int(lags[np.argmax(np.abs(corr))])


def shift(x: np.ndarray, lag: int) -> np.ndarray:
    """Delay (``lag > 0``) or advance (``lag < 0``) a signal, keeping its length."""
    x = np.asarray(x)
    out = np.zeros_like(x)
    if lag > 0:
        out[lag:] = x[: len(x) - lag]
    elif lag < 0:
        out[:lag] = x[-lag:]
    else:
        out[:] = x
    return out
