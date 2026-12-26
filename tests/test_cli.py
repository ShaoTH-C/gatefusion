import os
import zipfile

import numpy as np
import pytest

from gatefusion import Noise, cli
from gatefusion.data.tii import load
from gatefusion.synth import demo_course, synth

NAME = "flight-00a-demo"


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """a made-up flight in the folder layout of the dataset"""
    root = str(tmp_path_factory.mktemp("data"))
    folder = os.path.join(root, "raw", NAME)
    os.makedirs(folder)
    os.makedirs(os.path.join(root, "frames", NAME))
    rig, gates, path = demo_course(T=3.0)
    imu, cam_t, dets = synth(path, rig, gates, cam_rate=30, noise=Noise(), seed=0)

    def stamp(t):
        return np.round((np.asarray(t) + 100) * 1e6).astype(np.int64)

    def table(kind, t, x):
        np.savetxt(os.path.join(folder, f"{kind}_{NAME}.csv"), np.c_[stamp(t), x], "%.9f", ",", header=kind)

    table("imu", imu.t, np.c_[imu.acc, imu.gyr])
    table("gate_corners", cam_t[:3], np.tile(gates.reshape(1, -1), (3, 1)))
    table("drone_state", path.t, np.c_[path.p, path.q, path.v])
    names = [f"{k:05d}_{s}" for k, s in enumerate(stamp(cam_t))]
    with open(os.path.join(folder, f"camera_{NAME}.csv"), "w") as f:
        f.write("time,name\n" + "".join(f"{s},{n}.jpg\n" for s, n in zip(stamp(cam_t), names)))
    with zipfile.ZipFile(os.path.join(folder, f"label_{NAME}.zip"), "w") as z:
        for n, row in zip(names, dets):
            z.writestr(
                n + ".txt",
                "\n".join(
                    "0 0 0 0 0 " + " ".join(f"{u / 640} {v / 480} {2 * int(s)}" for (u, v), s in zip(g.uv, g.vis))
                    for g in row
                ),
            )
    rig.save(os.path.join(root, "rig.json"))
    return root


def test_run_prints_the_error_and_writes_the_track(root, tmp_path, capsys):
    out = os.path.join(tmp_path, "track.csv")
    cli.main(["run", NAME, "--root", root, "--rig", os.path.join(root, "rig.json"), "--out", out])
    said = capsys.readouterr().out.splitlines()
    assert len(said) == 2 and all(float(s.split()[-6]) < 0.1 for s in said)
    rows = np.loadtxt(out, delimiter=",", skiprows=1)
    ref = load(NAME, root).ref
    assert np.linalg.norm(rows[:, 1:4] - ref.at(rows[:, 0])[0], axis=1).max() < 0.2
    assert np.allclose(np.linalg.norm(rows[:, 4:8], axis=1), 1, atol=1e-5)


@pytest.mark.parametrize("command", list(cli.COMMANDS))
def test_help(command, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main([command, "--help"])
    said = capsys.readouterr().out
    assert e.value.code == 0 and (said.startswith("usage: gatefusion " + command))


def test_demo_needs_no_files(tmp_path, monkeypatch):
    monkeypatch.delenv("GATEFUSION_DATA", raising=False)
    out = tmp_path / "demo.csv"
    cli.main(["demo", "--out", str(out)])
    rows = np.loadtxt(out, delimiter=",", skiprows=1)
    assert rows.shape[1] == 11 and np.isfinite(rows).all()
    assert np.all(np.diff(rows[:, 0]) > 0)
    np.testing.assert_allclose(np.linalg.norm(rows[:, 4:8], axis=1), 1, atol=1e-5)


@pytest.mark.parametrize("field", ["labels", "ref"])
def test_evaluation_needs_both_inputs(root, field, monkeypatch, capsys):
    flight = load(NAME, root)
    setattr(flight, field, None)
    monkeypatch.setattr(cli.tii, "load", lambda *args: flight)
    with pytest.raises(SystemExit) as error:
        cli.main(["run", NAME, "--root", root, "--rig", os.path.join(root, "rig.json")])
    assert error.value.code == 2
    assert "gate labels and a reference" in capsys.readouterr().err


def test_calibration_reads_user_nominal(root, tmp_path, monkeypatch):
    from gatefusion import calib
    from gatefusion.structs import Rig

    def fit(flights, nominal, **options):
        assert len(flights) == 1 and flights[0].name == NAME
        assert nominal.td == pytest.approx(-0.011)
        assert options["every"] == 4
        return nominal, dict(
            td_se=0.0001, tr_se=0.0001, px_median=1, px_p90=2, corners=20, lag_se=0.0001, acc_rms=0.1
        )

    monkeypatch.setattr(calib, "calibrate_with_reference", fit)
    cli.main(
        [
            "calibrate",
            NAME,
            "--root",
            root,
            "--nominal",
            os.path.join(root, "rig.json"),
            "--every",
            "4",
            "--pool",
            "--out",
            str(tmp_path),
        ]
    )
    assert Rig.load(tmp_path / "auto-demo.json").tr == pytest.approx(-0.0095)
