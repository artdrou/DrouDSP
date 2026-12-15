"""Matplotlib helpers (needs the ``plot`` extra)."""

from __future__ import annotations

import numpy as np

from .measure import TransferFunction
from .thiele_small import ThieleSmall

__all__ = ["plot_response", "plot_impedance"]


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("plotting needs matplotlib: pip install 'speakermeas[plot]'") from exc
    return plt


def plot_response(tf: TransferFunction, band=(20, 20_000), title: str = "Frequency response"):
    """Magnitude (dB) and phase of a transfer function. Returns the figure."""
    plt = _plt()
    fig, (ax_m, ax_p) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    ax_m.semilogx(tf.frequency, tf.magnitude_db)
    ax_m.set_ylabel("Magnitude (dB)")
    ax_m.set_title(title)
    ax_p.semilogx(tf.frequency, np.degrees(np.angle(tf.response)))
    ax_p.set_ylabel("Phase (°)")
    ax_p.set_xlabel("Frequency (Hz)")
    for ax in (ax_m, ax_p):
        ax.grid(True, which="both", alpha=0.3)
        ax.set_xlim(band)
    fig.tight_layout()
    return fig


def plot_impedance(
    frequency: np.ndarray,
    z: np.ndarray,
    ts: ThieleSmall | None = None,
    band=(10, 20_000),
    label: str | None = None,
    reference: np.ndarray | None = None,
):
    """Impedance magnitude and phase, optionally annotated with T/S parameters."""
    plt = _plt()
    fig, (ax_m, ax_p) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    ax_m.semilogx(frequency, np.abs(z), lw=2.5, label=label or "measured")
    ax_p.semilogx(frequency, np.degrees(np.angle(z)), lw=2.5)
    if reference is not None:
        ax_m.semilogx(frequency, np.abs(reference), "k--", lw=1, label="model")
        ax_p.semilogx(frequency, np.degrees(np.angle(reference)), "k--", lw=1)
    ax_m.set_ylabel("|Z| (ohm)")
    ax_m.set_title("Impedance")
    ax_p.set_ylabel("Phase (°)")
    ax_p.set_xlabel("Frequency (Hz)")
    if ts is not None:
        ax_m.axvline(ts.fs, color="0.5", lw=0.8)
        ax_m.text(
            0.98,
            0.95,
            f"Fs = {ts.fs:.1f} Hz\nRe = {ts.re:.2f} Ω\nQms = {ts.qms:.2f}\n"
            f"Qes = {ts.qes:.2f}\nQts = {ts.qts:.2f}",
            transform=ax_m.transAxes,
            ha="right",
            va="top",
            family="monospace",
            bbox=dict(boxstyle="round", fc="white", ec="0.8"),
        )
    for ax in (ax_m, ax_p):
        ax.grid(True, which="both", alpha=0.3)
        ax.set_xlim(band)
    ax_m.legend(loc="upper left")
    fig.tight_layout()
    return fig
