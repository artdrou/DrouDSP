import numpy as np
import pytest

from speakermeas import impedance_model, ts_parameters, vas_added_mass
from speakermeas.cli import main

F = np.geomspace(5, 20_000, 4000)
DRIVER = dict(fs=48.0, re=5.8, qms=3.5, qes=0.42)


def test_ts_parameters_from_model():
    z = impedance_model(F, **DRIVER, le=0.4e-3)
    ts = ts_parameters(F, z, re=DRIVER["re"])
    assert ts.fs == pytest.approx(DRIVER["fs"], rel=0.01)
    assert ts.qms == pytest.approx(DRIVER["qms"], rel=0.02)
    assert ts.qes == pytest.approx(DRIVER["qes"], rel=0.02)
    qts = DRIVER["qms"] * DRIVER["qes"] / (DRIVER["qms"] + DRIVER["qes"])
    assert ts.qts == pytest.approx(qts, rel=0.02)


def test_ts_parameters_estimates_re():
    ts = ts_parameters(F, impedance_model(F, **DRIVER))
    assert ts.re == pytest.approx(DRIVER["re"], rel=0.02)


def test_ts_parameters_needs_a_peak():
    with pytest.raises(ValueError):
        ts_parameters(F, np.full_like(F, 8.0))


def test_vas_added_mass():
    # A driver with Mms = 20 g and fs = 40 Hz; adding 20 g halves the resonance by sqrt(2).
    mms, fs, sd = 0.020, 40.0, 0.0220
    vas = vas_added_mass(fs, fs / np.sqrt(2), 0.020, sd)
    cms = 1 / ((2 * np.pi * fs) ** 2 * mms)
    assert vas == pytest.approx(1.18 * 343**2 * cms * sd**2)


def test_cli_ts(tmp_path, capsys):
    z = impedance_model(F, **DRIVER)
    path = tmp_path / "z.csv"
    data = np.column_stack([F, z.real, z.imag, np.ones_like(F)])
    np.savetxt(path, data, delimiter=",", header="frequency,real,imag,coherence", comments="")
    assert main(["ts", str(path), "--re", str(DRIVER["re"])]) == 0
    assert "Qts" in capsys.readouterr().out


def test_cli_sweep(tmp_path):
    out = tmp_path / "sweep.wav"
    assert main(["sweep", str(out), "--duration", "1"]) == 0
    assert out.stat().st_size > 48_000
