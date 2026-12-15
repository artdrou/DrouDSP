"""Play and record through a sound card (needs the ``audio`` extra)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = ["play_record", "list_devices"]


def _sounddevice():
    try:
        import sounddevice
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "sound card access needs sounddevice: pip install 'speakermeas[audio]'"
        ) from exc
    return sounddevice


def list_devices() -> str:
    """Human-readable list of the available audio devices."""
    return str(_sounddevice().query_devices())


def play_record(
    signal: np.ndarray,
    fs: int,
    input_channels: Sequence[int] = (1, 2),
    output_channels: Sequence[int] = (1,),
    averages: int = 1,
    tail: float = 0.5,
    device=None,
) -> np.ndarray:
    """Play ``signal`` and record the inputs at the same time.

    Several takes are averaged in the time domain, which lowers uncorrelated
    noise by ``10 * log10(averages)`` dB.

    Args:
        signal: Mono excitation signal.
        fs: Sample rate in Hz.
        input_channels: 1-based input channels to record.
        output_channels: 1-based output channels that play the signal.
        averages: Number of takes to average.
        tail: Silence (s) appended to catch the system's decay.
        device: Device index or name passed to sounddevice.

    Returns:
        Array of shape ``(n_samples, len(input_channels))``.
    """
    sd = _sounddevice()
    out = np.pad(np.asarray(signal, dtype="float32"), (0, int(tail * fs)))
    out = np.tile(out[:, None], (1, len(output_channels)))
    acc = np.zeros((len(out), len(input_channels)))
    for _ in range(averages):
        rec = sd.playrec(
            out,
            samplerate=fs,
            input_mapping=list(input_channels),
            output_mapping=list(output_channels),
            device=device,
            blocking=True,
        )
        acc += rec
    return acc / averages
