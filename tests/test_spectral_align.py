import numpy as np
import pytest

from speakermeas import estimate_lag, frame, istft, overlap_add, shift, spectrum, stft


def test_frame_and_overlap_add_rectangular():
    x = np.arange(10, dtype=float)
    frames = frame(x, 4, 4)
    assert frames.shape == (3, 4)
    assert np.allclose(overlap_add(frames, 4)[:10], x)


@pytest.mark.parametrize("n_fft,hop", [(1024, 512), (1024, 256), (512, 128)])
def test_stft_perfect_reconstruction(n_fft, hop):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(10_000)
    y = istft(stft(x, n_fft, hop), n_fft, hop, length=len(x))
    assert np.allclose(x, y, atol=1e-10)


def test_spectrum_peak():
    fs = 8000
    t = np.arange(fs) / fs
    f, X = spectrum(np.sin(2 * np.pi * 440 * t), fs, window="hann")
    assert f[np.argmax(np.abs(X))] == pytest.approx(440)


@pytest.mark.parametrize("lag", [0, 37, -120])
def test_estimate_lag(lag):
    rng = np.random.default_rng(1)
    ref = rng.standard_normal(4000)
    assert estimate_lag(ref, shift(ref, lag)) == lag


def test_shift_keeps_length():
    x = np.arange(5)
    assert shift(x, 2).tolist() == [0, 0, 0, 1, 2]
    assert shift(x, -2).tolist() == [2, 3, 4, 0, 0]
