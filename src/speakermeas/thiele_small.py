"""Thiele-Small parameters from an impedance curve, and a matching model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["ThieleSmall", "ts_parameters", "vas_added_mass", "impedance_model"]

RHO_AIR = 1.18  # kg/m^3 at 25 °C
C_AIR = 343.0  # m/s


@dataclass(frozen=True)
class ThieleSmall:
    """Small-signal parameters of a loudspeaker driver in free air.

    Attributes:
        fs: Resonance frequency in Hz.
        re: Voice-coil DC resistance in ohms.
        z_max: Impedance magnitude at resonance in ohms.
        qms: Mechanical quality factor.
        qes: Electrical quality factor.
        qts: Total quality factor.
    """

    fs: float
    re: float
    z_max: float
    qms: float
    qes: float
    qts: float

    def __str__(self) -> str:
        return (
            f"Fs  = {self.fs:8.2f} Hz\n"
            f"Re  = {self.re:8.2f} ohm\n"
            f"Zmax= {self.z_max:8.2f} ohm\n"
            f"Qms = {self.qms:8.3f}\n"
            f"Qes = {self.qes:8.3f}\n"
            f"Qts = {self.qts:8.3f}"
        )


def _crossing(f: np.ndarray, z: np.ndarray, level: float, i0: int, i1: int) -> float:
    """Frequency where ``z`` crosses ``level`` between indices i0 and i1 (log-interpolated)."""
    za, zb = z[i0], z[i1]
    t = (level - za) / (zb - za)
    return float(np.exp(np.log(f[i0]) + t * (np.log(f[i1]) - np.log(f[i0]))))


def ts_parameters(
    frequency: np.ndarray,
    z: np.ndarray,
    re: float | None = None,
    search: tuple[float, float] = (10.0, 1000.0),
) -> ThieleSmall:
    """Estimate Fs, Qms, Qes and Qts from an impedance curve.

    Uses the classic three-point method: the resonance peak gives ``Fs`` and
    ``Zmax``, and the two frequencies where ``|Z| = sqrt(Zmax * Re)`` give the
    bandwidth used for ``Qms``.

    Args:
        frequency: Frequencies in Hz, increasing.
        z: Complex impedance or impedance magnitude in ohms.
        re: Voice-coil DC resistance measured with an ohmmeter. If omitted, it
            is estimated as the minimum of ``|Z|`` above the resonance, which
            overestimates it slightly when the voice-coil inductance is high.
        search: Frequency band (Hz) in which to look for the resonance.
    """
    f = np.asarray(frequency, dtype=float)
    mag = np.abs(np.asarray(z))
    band = np.flatnonzero((f >= search[0]) & (f <= search[1]))
    if band.size < 3:
        raise ValueError("not enough points in the search band")

    i_peak = band[np.argmax(mag[band])]
    if i_peak in (band[0], band[-1]):
        raise ValueError("no resonance peak inside the search band")

    # Refine the peak with a parabola on log-frequency.
    y0, y1, y2 = mag[i_peak - 1 : i_peak + 2]
    denom = y0 - 2 * y1 + y2
    delta = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
    lf = np.log(f[i_peak - 1 : i_peak + 2])
    fs = float(np.exp(lf[1] + delta * (lf[2] - lf[0]) / 2))
    z_max = float(y1 - 0.25 * (y0 - y2) * delta)

    if re is None:
        re = float(mag[i_peak:].min())
    r0 = z_max / re
    if r0 <= 1:
        raise ValueError("Re must be lower than the impedance peak")

    level = np.sqrt(z_max * re)
    lo = np.flatnonzero(mag[:i_peak] < level)
    hi = np.flatnonzero(mag[i_peak:] < level)
    if lo.size == 0 or hi.size == 0:
        raise ValueError("impedance curve does not cover the resonance bandwidth")
    i_lo = lo[-1]
    i_hi = i_peak + hi[0]
    f1 = _crossing(f, mag, level, i_lo, i_lo + 1)
    f2 = _crossing(f, mag, level, i_hi - 1, i_hi)

    fs_geo = np.sqrt(f1 * f2)
    qms = fs_geo * np.sqrt(r0) / (f2 - f1)
    qes = qms / (r0 - 1)
    qts = qms * qes / (qms + qes)
    return ThieleSmall(fs=fs, re=re, z_max=z_max, qms=float(qms), qes=float(qes), qts=float(qts))


def vas_added_mass(fs: float, fs_loaded: float, added_mass: float, sd: float) -> float:
    """Equivalent compliance volume Vas (m^3) with the added-mass method.

    Measure ``fs`` in free air, then ``fs_loaded`` with a known mass stuck on
    the cone.

    Args:
        fs: Free-air resonance in Hz.
        fs_loaded: Resonance with the added mass in Hz.
        added_mass: Added mass in kg.
        sd: Effective piston area in m^2.
    """
    if not 0 < fs_loaded < fs:
        raise ValueError("the loaded resonance must be lower than the free-air one")
    mms = added_mass / ((fs / fs_loaded) ** 2 - 1)
    cms = 1 / ((2 * np.pi * fs) ** 2 * mms)
    return float(RHO_AIR * C_AIR**2 * cms * sd**2)


def impedance_model(
    frequency: np.ndarray,
    fs: float,
    re: float,
    qms: float,
    qes: float,
    le: float = 0.0,
) -> np.ndarray:
    """Complex impedance of a driver in free air (lumped-element model).

    ``Z = Re + j w Le + Res / (1 + j Qms (f/fs - fs/f))`` with
    ``Res = Re * Qms / Qes``. Useful to test the estimators and as a
    reference curve.
    """
    f = np.asarray(frequency, dtype=float)
    res = re * qms / qes
    with np.errstate(divide="ignore", invalid="ignore"):
        motional = res / (1 + 1j * qms * (f / fs - fs / f))
    motional = np.where(f > 0, motional, 0)
    return re + 1j * 2 * np.pi * f * le + motional
