import numpy as np
import pytest
import scipy.signal

from speakermeas import (
    harmonic_impulse_responses,
    impedance,
    impedance_model,
    impulse_response,
    log_sweep,
    transfer_function,
)

FS = 48_000


def _band(f, lo, hi):
    return (f > lo) & (f < hi)


def test_transfer_function_of_known_filter():
    b, a = scipy.signal.butter(2, 1000, fs=FS)
    rng = np.random.default_rng(2)
    x = rng.standard_normal(FS * 4)
    y = scipy.signal.lfilter(b, a, x) + 1e-4 * rng.standard_normal(len(x))
    tf = transfer_function(x, y, FS, n_fft=4096)
    _, h_ref = scipy.signal.freqz(b, a, worN=tf.frequency, fs=FS)
    sel = _band(tf.frequency, 50, 5000)
    assert np.allclose(np.abs(tf.response[sel]), np.abs(h_ref[sel]), rtol=0.03)
    assert tf.coherence[sel].min() > 0.99


def test_impedance_voltage_divider():
    """Simulate a driver in series with a 10 ohm resistor and recover its impedance."""
    r_ref = 10.0
    n = 2**16
    rng = np.random.default_rng(3)
    v_total = rng.standard_normal(n * 8)
    # Build the resistor voltage in the frequency domain: V_r = V_total * R / (R + Z).
    f = np.fft.rfftfreq(len(v_total), 1 / FS)
    z = impedance_model(f, fs=55, re=6.0, qms=4.0, qes=0.5, le=0.3e-3)
    v_r = np.fft.irfft(np.fft.rfft(v_total) * r_ref / (r_ref + z), len(v_total))
    meas = impedance(v_total, v_r, r_ref, FS, n_fft=n)
    z_ref = impedance_model(meas.frequency, fs=55, re=6.0, qms=4.0, qes=0.5, le=0.3e-3)
    sel = _band(meas.frequency, 20, 10_000)
    assert np.allclose(np.abs(meas.response[sel]), np.abs(z_ref[sel]), rtol=0.02)


def test_impulse_response_recovers_filter():
    sweep = log_sweep(20, 20_000, duration=2, fs=FS)
    b, a = scipy.signal.butter(2, [200, 4000], btype="band", fs=FS)
    y = scipy.signal.lfilter(b, a, np.pad(sweep.signal, (0, FS)))
    ir = impulse_response(y, sweep)
    h_meas = np.fft.rfft(ir[:8192], 2**16)
    f = np.fft.rfftfreq(2**16, 1 / FS)
    _, h_ref = scipy.signal.freqz(b, a, worN=f, fs=FS)
    sel = _band(f, 100, 8000)
    err_db = 20 * np.log10(np.abs(h_meas[sel]) / np.abs(h_ref[sel]))
    assert np.max(np.abs(err_db)) < 0.5


def test_harmonic_separation():
    """A quadratic non-linearity creates a 2nd harmonic response, a linear system does not."""
    sweep = log_sweep(50, 10_000, duration=2, fs=FS, fade_out=0.05)
    x = np.pad(sweep.signal, (0, FS // 2))

    def energy(y):
        ir = impulse_response(y, sweep)
        return [float(np.sum(h**2)) for h in harmonic_impulse_responses(ir, sweep, orders=3)]

    linear = energy(0.8 * x)
    distorted = energy(x + 0.2 * x**2)
    assert linear[1] < 1e-4 * linear[0]
    assert distorted[1] > 1e-3 * distorted[0]


def test_harmonics_need_synchronized_sweep():
    sweep = log_sweep(synchronized=False, duration=1)
    with pytest.raises(ValueError):
        harmonic_impulse_responses(np.zeros(10), sweep)
