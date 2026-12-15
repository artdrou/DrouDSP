# speaker-measurement

[![tests](https://github.com/artdrou/speaker-measurement/actions/workflows/tests.yml/badge.svg)](https://github.com/artdrou/speaker-measurement/actions/workflows/tests.yml)

`speakermeas` is a small Python toolkit to measure loudspeakers with a sound card:
frequency responses, impulse responses, harmonic distortion, impedance curves and
Thiele-Small parameters.

![Impedance of a simulated woofer and its Thiele-Small parameters](docs/impedance.png)

*Impedance estimated from a simulated voltage-divider measurement (blue) against the
driver model (dashed), produced by [`examples/simulated_driver.py`](examples/simulated_driver.py).*

## Features

| Module | What it does |
| --- | --- |
| `signals` | Exponential sweeps (with Novak's synchronization), sines, fades, padding |
| `measure` | H1 transfer function with coherence, impedance from a voltage divider, impulse response by deconvolution, harmonic impulse responses |
| `thiele_small` | Fs, Re, Qms, Qes, Qts from an impedance curve; Vas with the added-mass method; lumped-element impedance model |
| `spectral` | One-sided spectra, framing, overlap-add, perfect-reconstruction STFT |
| `align` | Delay estimation by cross-correlation, signal shifting |
| `hardware` | Play and record through a sound card, with averaging |
| `plotting` | Frequency response and impedance plots |

Every estimator is checked against synthetic systems with a known answer
(filters, a driver model, a quadratic non-linearity): see [`tests/`](tests).

## Install

```bash
pip install "speakermeas[all] @ git+https://github.com/artdrou/speaker-measurement"
```

The core only needs NumPy and SciPy. The `plot` extra adds matplotlib, the `audio`
extra adds sounddevice for sound card access.

## Command line

```bash
speakermeas devices                                  # list sound cards
speakermeas sweep sweep.wav --f0 20 --f1 20000 --duration 5
speakermeas impedance --resistor 10 --re 6.2 --csv z.csv --plot
speakermeas ts z.csv --re 6.2 --plot                 # T/S parameters from a saved curve
speakermeas response --csv response.csv --plot       # transfer function B / A
```

## Measuring impedance

```
 amp + ──●── driver ──●── R_ref ──┐
         │            │           │
      input A      input B     amp − / GND
```

The amplifier drives the driver in series with a reference resistor (typically
10 Ω, 1 % tolerance), the resistor on the ground side. Input A records the voltage
across driver and resistor, input B the voltage across the resistor alone, which is
proportional to the current. Then

```
Z = R_ref * (V_A / V_B - 1)
```

Measure Re with an ohmmeter and pass it with `--re`: it gives more accurate Q values
than the estimate taken from the curve.

## Python API

```python
import numpy as np
from speakermeas import log_sweep, impulse_response, harmonic_impulse_responses
from speakermeas.hardware import play_record

sweep = log_sweep(20, 20_000, duration=3, fs=48_000, amplitude=0.3)
rec = play_record(sweep.signal, sweep.fs, input_channels=(1,), averages=3)

ir = impulse_response(rec[:, 0], sweep)
h1, h2, h3 = harmonic_impulse_responses(ir, sweep, orders=3)

f = np.fft.rfftfreq(len(h1), 1 / sweep.fs)
thd2_db = 20 * np.log10(np.abs(np.fft.rfft(h2)) / np.abs(np.fft.rfft(h1)))
```

## References

- A. Farina, *Simultaneous measurement of impulse response and distortion with a
  swept-sine technique*, AES 108th Convention, 2000.
- A. Novak, L. Simon, F. Kadlec, P. Lotton, *Nonlinear system identification using
  exponential swept-sine signal*, IEEE Trans. Instrum. Meas., 2010.
- R. H. Small, *Direct-radiator loudspeaker system analysis*, JAES, 1972.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

## License

MIT
