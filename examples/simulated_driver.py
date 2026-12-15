"""End-to-end example on a simulated driver, no sound card needed.

1. Generate a synchronized log sweep.
2. Simulate the voltage-divider impedance measurement of a woofer
   (reference resistor in series with the driver), with a little noise.
3. Estimate the impedance and the Thiele-Small parameters.
4. Plot the result against the model.

Run:  python examples/simulated_driver.py  [output.png]
"""

import sys

import numpy as np

from speakermeas import impedance, impedance_model, log_sweep, ts_parameters
from speakermeas.plotting import plot_impedance

FS = 48_000
R_REF = 10.0
DRIVER = dict(fs=52.0, re=6.2, qms=4.1, qes=0.48, le=0.35e-3)


def simulate_divider(v_total: np.ndarray) -> np.ndarray:
    """Voltage across the reference resistor: V_r = V_total * R / (R + Z)."""
    f = np.fft.rfftfreq(len(v_total), 1 / FS)
    z = impedance_model(f, **DRIVER)
    return np.fft.irfft(np.fft.rfft(v_total) * R_REF / (R_REF + z), len(v_total))


def main(output: str | None = None) -> None:
    sweep = log_sweep(5, 5000, duration=4, fs=FS, amplitude=0.5)
    v_total = np.pad(sweep.signal, (0, FS))
    v_res = simulate_divider(v_total)
    rng = np.random.default_rng(0)
    v_res += 1e-5 * rng.standard_normal(len(v_res))

    z = impedance(v_total, v_res, R_REF, FS)
    ts = ts_parameters(z.frequency, z.response, re=DRIVER["re"])
    print(ts)

    sel = (z.frequency >= 5) & (z.frequency <= 5000)
    fig = plot_impedance(
        z.frequency[sel],
        z.response[sel],
        ts,
        band=(5, 5000),
        label="estimated",
        reference=impedance_model(z.frequency[sel], **DRIVER),
    )
    if output:
        fig.savefig(output, dpi=120)
        print(f"saved {output}")
    else:
        import matplotlib.pyplot as plt

        plt.show()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
