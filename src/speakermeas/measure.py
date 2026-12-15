"""Measurement processing: transfer functions, impedance and impulse responses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.signal

from .signals import Sweep

__all__ = [
    "TransferFunction",
    "transfer_function",
    "impedance",
    "impulse_response",
    "harmonic_impulse_responses",
]


@dataclass(frozen=True)
class TransferFunction:
    """Frequency response estimate.

    Attributes:
        frequency: Frequencies in Hz.
        response: Complex response ``Y / X``.
        coherence: Magnitude-squared coherence between input and output
            (1 means a perfectly linear, noise-free measurement).
    """

    frequency: np.ndarray
    response: np.ndarray
    coherence: np.ndarray

    @property
    def magnitude_db(self) -> np.ndarray:
        return 20 * np.log10(np.maximum(np.abs(self.response), 1e-12))

    @property
    def phase(self) -> np.ndarray:
        return np.unwrap(np.angle(self.response))


def transfer_function(
    x: np.ndarray, y: np.ndarray, fs: float, n_fft: int = 8192, window: str = "hann"
) -> TransferFunction:
    """H1 estimate of the transfer function from input ``x`` to output ``y``.

    Uses averaged cross- and auto-spectra (Welch method), which reduces the
    influence of noise on the output channel: ``H1 = Sxy / Sxx``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same length")
    n_fft = min(n_fft, len(x))
    kwargs = dict(fs=fs, window=window, nperseg=n_fft)
    f, sxy = scipy.signal.csd(x, y, **kwargs)
    _, sxx = scipy.signal.welch(x, **kwargs)
    _, coh = scipy.signal.coherence(x, y, **kwargs)
    h = np.divide(sxy, sxx, out=np.zeros_like(sxy), where=sxx > 0)
    return TransferFunction(frequency=f, response=h, coherence=coh)


def impedance(
    v_total: np.ndarray,
    v_resistor: np.ndarray,
    r_ref: float,
    fs: float,
    n_fft: int = 65_536,
) -> TransferFunction:
    """Loudspeaker impedance from a voltage-divider measurement.

    The amplifier drives a reference resistor ``r_ref`` in series with the
    loudspeaker. ``v_total`` is the voltage across both, ``v_resistor`` the
    voltage across the resistor only (it is proportional to the current).
    Then ``Z = r_ref * (V_total / V_resistor - 1)``.

    The default ``n_fft`` gives a resolution below 1 Hz at 48 kHz, which is
    needed to resolve the narrow resonance peak of a woofer.

    Returns:
        A :class:`TransferFunction` whose ``response`` is the complex
        impedance in ohms.
    """
    tf = transfer_function(v_resistor, v_total, fs, n_fft=n_fft)
    return TransferFunction(tf.frequency, r_ref * (tf.response - 1), tf.coherence)


def impulse_response(
    recording: np.ndarray, sweep: Sweep, regularization: float = 1e-6
) -> np.ndarray:
    """Impulse response from a recorded sweep, by regularized spectral division.

    The result is circular and has length ``2 * len(recording)``: the linear
    impulse response starts at index 0, and with a synchronized sweep the
    harmonic responses appear at the end of the array (negative time), see
    :func:`harmonic_impulse_responses`.

    Args:
        recording: System output, starting at the same time as the sweep.
        sweep: The sweep that excited the system.
        regularization: Relative regularization outside the sweep band, which
            avoids dividing by near-zero values.
    """
    n = 2 * max(len(recording), len(sweep.signal))
    x = np.fft.rfft(sweep.signal, n)
    y = np.fft.rfft(recording, n)
    f = np.fft.rfftfreq(n, 1 / sweep.fs)

    power = np.abs(x) ** 2
    eps = regularization * power.max() * np.ones_like(power)
    outside = (f < sweep.f0) | (f > sweep.f1)
    eps[outside] = power.max()
    return np.fft.irfft(y * np.conj(x) / (power + eps), n)


def harmonic_impulse_responses(
    ir: np.ndarray, sweep: Sweep, orders: int = 5, length: int | None = None
) -> list[np.ndarray]:
    """Split a deconvolved impulse response into harmonic impulse responses.

    Only meaningful for a synchronized sweep. Harmonic ``n`` is found
    ``sweep.rate * ln(n)`` seconds before the linear response.

    Args:
        ir: Circular impulse response from :func:`impulse_response`.
        sweep: The synchronized sweep used for the measurement.
        orders: Number of orders to extract (1 = linear response).
        length: Samples kept per harmonic. Defaults to just under the gap
            between the two highest orders.
    """
    if not sweep.synchronized:
        raise ValueError("harmonic separation needs a synchronized sweep")
    gap = sweep.fs * (sweep.harmonic_delay(orders) - sweep.harmonic_delay(orders - 1))
    length = length or max(int(gap * 0.9), 1)
    pre = length // 20  # keep a few samples before each onset
    out = []
    for order in range(1, orders + 1):
        start = -int(round(sweep.harmonic_delay(order) * sweep.fs)) - pre
        idx = (start + np.arange(length)) % len(ir)
        out.append(ir[idx])
    return out
