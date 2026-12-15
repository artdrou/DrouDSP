import numpy as np
import pytest

from speakermeas import fade, log_sweep, pad, sine


def test_sweep_instantaneous_frequency_spans_band():
    s = log_sweep(20, 20_000, duration=2, fs=48_000, synchronized=False)
    f = s.instantaneous_frequency()
    assert f[0] == pytest.approx(20)
    assert f[-1] == pytest.approx(20_000, rel=1e-3)
    assert s.duration == pytest.approx(2, abs=1 / 48_000)


def test_synchronized_sweep_condition():
    # Novak: f0 * L must be an integer so that harmonics stay in phase.
    s = log_sweep(20, 20_000, duration=3, fs=48_000, synchronized=True)
    assert s.f0 * s.rate == pytest.approx(round(s.f0 * s.rate))
    assert s.duration == pytest.approx(3, rel=0.05)


def test_sweep_amplitude_and_fades():
    s = log_sweep(amplitude=0.5, fs=48_000, fade_in=0.05, fade_out=0.01)
    assert np.max(np.abs(s.signal)) <= 0.5 + 1e-12
    assert s.signal[0] == 0
    assert abs(s.signal[-1]) < 0.01


def test_sweep_rejects_bad_band():
    with pytest.raises(ValueError):
        log_sweep(1000, 100)
    with pytest.raises(ValueError):
        log_sweep(20, 30_000, fs=48_000)


def test_sine_frequency():
    fs = 48_000
    x = sine(1000, 1.0, fs)
    peak = np.argmax(np.abs(np.fft.rfft(x)))
    assert np.fft.rfftfreq(len(x), 1 / fs)[peak] == pytest.approx(1000)


@pytest.mark.parametrize("shape", ["hann", "linear"])
def test_fade_shapes(shape):
    x = np.ones(1000)
    y = fade(x, 1000, 0.1, 0.2, shape=shape)
    assert y[0] == 0
    assert np.all(y[100:800] == 1)
    assert np.all(np.diff(y[:100]) >= 0)
    assert np.all(np.diff(y[800:]) <= 0)


def test_pad_positions():
    x = np.array([1.0, 2.0])
    assert pad(x, 4, "end").tolist() == [1, 2, 0, 0]
    assert pad(x, 4, "start").tolist() == [0, 0, 1, 2]
    assert pad(x, 4, "middle").tolist() == [0, 1, 2, 0]
    with pytest.raises(ValueError):
        pad(x, 1)
