"""Command-line interface: ``speakermeas <command> ...``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.io.wavfile

from . import hardware
from .measure import TransferFunction, impedance, transfer_function
from .signals import log_sweep
from .thiele_small import ts_parameters


def _save_csv(path: Path, tf: TransferFunction) -> None:
    data = np.column_stack([tf.frequency, tf.response.real, tf.response.imag, tf.coherence])
    np.savetxt(path, data, delimiter=",", header="frequency,real,imag,coherence", comments="")
    print(f"saved {path}")


def _load_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    return data[:, 0], data[:, 1] + 1j * data[:, 2]


def _sweep_args(p: argparse.ArgumentParser, f0: float, f1: float, duration: float) -> None:
    p.add_argument("--f0", type=float, default=f0, help="start frequency (Hz)")
    p.add_argument("--f1", type=float, default=f1, help="end frequency (Hz)")
    p.add_argument("--duration", type=float, default=duration, help="sweep duration (s)")
    p.add_argument("--fs", type=int, default=48_000, help="sample rate (Hz)")
    p.add_argument("--amplitude", type=float, default=0.5, help="peak amplitude (0-1)")


def _record_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--averages", type=int, default=3, help="number of takes to average")
    p.add_argument(
        "--inputs",
        type=int,
        nargs=2,
        default=(1, 2),
        metavar=("A", "B"),
        help="input channels (1-based): A = reference or total voltage, "
        "B = measured or resistor voltage",
    )
    p.add_argument("--output", type=int, default=1, help="output channel (1-based)")
    p.add_argument("--device", default=None, help="sound card index or name")
    p.add_argument("--csv", type=Path, help="save the result as CSV")
    p.add_argument("--plot", action="store_true", help="show a plot (needs matplotlib)")


def _measure(args) -> np.ndarray:
    sweep = log_sweep(args.f0, args.f1, args.duration, args.fs, args.amplitude)
    rec = hardware.play_record(
        sweep.signal,
        args.fs,
        input_channels=args.inputs,
        output_channels=(args.output,),
        averages=args.averages,
        device=args.device,
    )
    return rec


def cmd_devices(args) -> None:
    print(hardware.list_devices())


def cmd_sweep(args) -> None:
    sweep = log_sweep(args.f0, args.f1, args.duration, args.fs, args.amplitude)
    scipy.io.wavfile.write(args.output, args.fs, sweep.signal.astype(np.float32))
    print(f"saved {args.output}: {sweep.duration:.3f} s, {args.f0:g}-{args.f1:g} Hz")


def cmd_response(args) -> None:
    rec = _measure(args)
    tf = transfer_function(rec[:, 0], rec[:, 1], args.fs)
    if args.csv:
        _save_csv(args.csv, tf)
    if args.plot:
        from .plotting import plot_response

        plot_response(tf, band=(args.f0, args.f1))
        import matplotlib.pyplot as plt

        plt.show()


def cmd_impedance(args) -> None:
    rec = _measure(args)
    z = impedance(rec[:, 0], rec[:, 1], args.resistor, args.fs)
    if args.csv:
        _save_csv(args.csv, z)
    ts = ts_parameters(z.frequency, z.response, re=args.re)
    print(ts)
    if args.plot:
        from .plotting import plot_impedance

        plot_impedance(z.frequency, z.response, ts, band=(args.f0, args.f1))
        import matplotlib.pyplot as plt

        plt.show()


def cmd_ts(args) -> None:
    f, z = _load_csv(args.csv_file)
    ts = ts_parameters(f, z, re=args.re, search=(args.fmin, args.fmax))
    print(ts)
    if args.plot:
        from .plotting import plot_impedance

        plot_impedance(f, z, ts)
        import matplotlib.pyplot as plt

        plt.show()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="speakermeas", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("devices", help="list sound cards")
    p.set_defaults(func=cmd_devices)

    p = sub.add_parser("sweep", help="write a synchronized log sweep to a WAV file")
    p.add_argument("output", type=Path)
    _sweep_args(p, 20, 20_000, 5)
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("response", help="measure a transfer function (B / A)")
    _sweep_args(p, 20, 20_000, 3)
    _record_args(p)
    p.set_defaults(func=cmd_response)

    p = sub.add_parser("impedance", help="measure impedance with a reference resistor")
    p.add_argument("--resistor", type=float, required=True, help="reference resistor (ohm)")
    p.add_argument("--re", type=float, default=None, help="voice-coil DC resistance (ohm)")
    _sweep_args(p, 5, 5_000, 3)
    _record_args(p)
    p.set_defaults(func=cmd_impedance)

    p = sub.add_parser("ts", help="Thiele-Small parameters from an impedance CSV")
    p.add_argument("csv_file", type=Path)
    p.add_argument("--re", type=float, default=None, help="voice-coil DC resistance (ohm)")
    p.add_argument("--fmin", type=float, default=10, help="resonance search start (Hz)")
    p.add_argument("--fmax", type=float, default=1000, help="resonance search end (Hz)")
    p.add_argument("--plot", action="store_true")
    p.set_defaults(func=cmd_ts)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (ValueError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
