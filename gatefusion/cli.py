"""Run a synthetic flight or process labelled local flight logs."""

import argparse
import os

import numpy as np
from scipy.spatial.transform import Rotation

from . import __version__, calib
from .data import tii
from .filter import Noise
from .runner import race_window, run, score, start_state
from .structs import Rig, State


def _report(track, ref, rig, out, window=None):
    windows = [("whole flight", None)]
    if window:
        windows.append(("race window", window))
    for label, bounds in windows:
        s = score(track, ref, rig, window=bounds)
        print(f"{label:<13} {s['pos']:.3f} m  {s['rot_deg']:.2f} deg  {s['vel']:.3f} m/s")
    if out:
        rows = np.c_[track.t, track.p, Rotation.from_matrix(track.R).as_quat(), track.v]
        np.savetxt(out, rows, "%.6f", ",", header="t,x,y,z,qx,qy,qz,qw,vx,vy,vz", comments="")


def _demo(argv):
    from .synth import demo_course, synth

    parser = argparse.ArgumentParser(
        prog="gatefusion demo", description="Simulate a five-second flight over eight gates"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", help="write the track as CSV")
    args = parser.parse_args(argv)
    rig, gates, ref = demo_course(T=5.0)
    imu, cam_t, detections = synth(ref, rig, gates, cam_rate=30, noise=Noise(), seed=args.seed)
    p, R, v = ref.at(cam_t[0])
    start = State(cam_t[0], p[0], v[0], R[0] @ rig.R_rb)
    track = run(imu, rig, start, cam_t=cam_t, detections=detections, gates=gates)
    _report(track, ref, rig, args.out)


def _run(argv):
    parser = argparse.ArgumentParser(
        prog="gatefusion run", description="Evaluate labelled TII observations against the reference"
    )
    root = os.environ.get("GATEFUSION_DATA")
    parser.add_argument("flight", help="directory name under ROOT/raw")
    parser.add_argument("--root", default=root, required=root is None, help="default $GATEFUSION_DATA")
    parser.add_argument("--rig", required=True, help="calibrated rig JSON")
    parser.add_argument("--out", help="write the track as CSV")
    args = parser.parse_args(argv)
    flight = tii.load(args.flight, args.root)
    if flight.labels is None or flight.ref is None:
        parser.error("Evaluation needs gate labels and a reference trajectory")
    rig = Rig.load(args.rig)
    track = run(
        flight.imu,
        rig,
        start_state(flight, rig),
        cam_t=flight.cam_t,
        detections=flight.labels,
        gates=flight.gates,
        noise=tii.noise(flight.name),
    )
    if not len(track.t):
        parser.error("No images after the initial state")
    window = race_window(flight) if np.any(np.linalg.norm(flight.ref.v, axis=1) > 2) else None
    _report(track, flight.ref, rig, args.out, window)


def _calibrate(argv):
    calib.main(argv, prog="gatefusion calibrate")


COMMANDS = {"demo": _demo, "run": _run, "calibrate": _calibrate}


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="gatefusion", description="Visual-inertial estimation with mapped points"
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("args", nargs=argparse.REMAINDER, help="see gatefusion COMMAND --help")
    args = parser.parse_args(argv)
    try:
        COMMANDS[args.command](args.args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
