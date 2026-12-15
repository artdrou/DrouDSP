"""Test signal generation: exponential sweeps, sines, fades and padding."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Sweep", "log_sweep", "sine", "fade", "pad", "silence"]


@dataclass(frozen=True)
class Sweep:
    """An exponential sine sweep and the parameters needed to deconvolve it.

    Attributes:
        signal: Sweep samples.
        fs: Sample rate in Hz.
        f0: Start frequency in Hz.
        f1: End frequency in Hz.
        rate: Sweep rate ``L`` in seconds, such that the instantaneous
            frequency is ``f0 * exp(t / L)``.
        synchronized: True if the sweep satisfies Novak's synchronization
            condition, which keeps the phase of the harmonics aligned and lets
            the harmonic impulse responses be separated after deconvolution.
    """

    signal: np.ndarray
    fs: int
    f0: float
    f1: float
    rate: float
    synchronized: bool

    @property
    def duration(self) -> float:
        return len(self.signal) / self.fs

    @property
    def time(self) -> np.ndarray:
        return np.arange(len(self.signal)) / self.fs

    def instantaneous_frequency(self) -> np.ndarray:
        """Instantaneous frequency in Hz at every sample."""
        return self.f0 * np.exp(self.time / self.rate)

    def harmonic_delay(self, order: int) -> float:
        """Time advance (s) of the impulse response of harmonic ``order``.

        After deconvolution, harmonic ``n`` appears ``rate * ln(n)`` seconds
        before the linear impulse response.
        """
        if order < 1:
            raise ValueError("harmonic order must be >= 1")
        return self.rate * np.log(order)


def log_sweep(
    f0: float = 20.0,
    f1: float = 20_000.0,
    duration: float = 5.0,
    fs: int = 48_000,
    amplitude: float = 0.95,
    synchronized: bool = True,
    fade_in: float = 0.05,
    fade_out: float = 0.01,
) -> Sweep:
    """Generate an exponential (logarithmic) sine sweep.

    With ``synchronized=True`` the sweep rate is rounded so that the sweep
    follows Novak et al., "Nonlinear system identification using exponential
    swept-sine signal", IEEE Trans. Instrum. Meas., 2010. The duration then
    changes slightly from the requested value.

    Args:
        f0: Start frequency in Hz.
        f1: End frequency in Hz.
        duration: Requested duration in seconds.
        fs: Sample rate in Hz.
        amplitude: Peak amplitude.
        synchronized: Apply Novak's synchronization condition.
        fade_in: Fade-in length in seconds.
        fade_out: Fade-out length in seconds.
    """
    if not 0 < f0 < f1 <= fs / 2:
        raise ValueError("expected 0 < f0 < f1 <= fs / 2")
    if duration <= 0:
        raise ValueError("duration must be positive")

    log_ratio = np.log(f1 / f0)
    if synchronized:
        rate = max(np.round(f0 * duration / log_ratio), 1.0) / f0
        duration = rate * log_ratio
    else:
        rate = duration / log_ratio

    t = np.arange(int(round(duration * fs))) / fs
    x = amplitude * np.sin(2 * np.pi * f0 * rate * (np.exp(t / rate) - 1))
    x = fade(x, fs, fade_in, fade_out)
    return Sweep(signal=x, fs=int(fs), f0=f0, f1=f1, rate=float(rate), synchronized=synchronized)


def sine(
    frequency: float,
    duration: float,
    fs: int = 48_000,
    amplitude: float = 0.95,
    phase: float = 0.0,
) -> np.ndarray:
    """Pure sine tone."""
    t = np.arange(int(round(duration * fs))) / fs
    return amplitude * np.sin(2 * np.pi * frequency * t + phase)


def fade(
    x: np.ndarray,
    fs: int,
    fade_in: float = 0.01,
    fade_out: float = 0.01,
    shape: str = "hann",
) -> np.ndarray:
    """Apply a fade-in and a fade-out to a signal.

    Args:
        x: Input signal (1-D).
        fs: Sample rate in Hz.
        fade_in: Fade-in length in seconds.
        fade_out: Fade-out length in seconds.
        shape: ``"hann"`` (raised cosine) or ``"linear"``.
    """
    n_in = int(round(fade_in * fs))
    n_out = int(round(fade_out * fs))
    if n_in + n_out > len(x):
        raise ValueError("fades are longer than the signal")

    def ramp(n: int) -> np.ndarray:
        if shape == "linear":
            return np.linspace(0.0, 1.0, n, endpoint=False)
        if shape == "hann":
            return 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / max(n, 1))
        raise ValueError(f"unknown fade shape: {shape!r}")

    gain = np.ones(len(x))
    if n_in:
        gain[:n_in] = ramp(n_in)
    if n_out:
        gain[len(x) - n_out :] = ramp(n_out)[::-1]
    return x * gain


def pad(x: np.ndarray, length: int, where: str = "end") -> np.ndarray:
    """Zero-pad a signal to ``length`` samples at the start, middle or end."""
    if length < len(x):
        raise ValueError("cannot pad to a shorter length")
    extra = length - len(x)
    if where == "end":
        return np.pad(x, (0, extra))
    if where == "start":
        return np.pad(x, (extra, 0))
    if where == "middle":
        return np.pad(x, (extra // 2, extra - extra // 2))
    raise ValueError(f"unknown padding position: {where!r}")


def silence(duration: float, fs: int = 48_000) -> np.ndarray:
    """Array of zeros of the given duration."""
    return np.zeros(int(round(duration * fs)))
