"""Score labelled autonomous TII flights from a local copy of the logs."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

import gatefusion as gf
from gatefusion import calib, consistency
from gatefusion.data import tii

FLIGHTS = (
    "flight-05a-ellipse",
    "flight-06a-ellipse",
    "flight-11a-lemniscate",
    "flight-12a-lemniscate",
    "flight-17a-trackRATM",
    "flight-18a-trackRATM",
)


def gap_diagnostic(flight, rig, track):
    # These reference adjustments apply only to the covariance diagnostic.
    own = replace(rig, R_rb=calib.align(flight.imu, flight.ref)[0])
    offsets = consistency.ref_clock(track, flight.ref, own)
    error = gf.nees(track, flight.ref, own, offsets)["nees_pos"]
    t0, t1 = gf.race_window(flight)
    window = (track.t >= t0) & (track.t <= t1)
    gap = consistency.gap_mask(track, min_len=0.30)
    for label, selected in [("in gaps", window & gap), ("outside gaps", window & ~gap)]:
        if selected.any():
            print(f"  aligned position NEES {label} = {error[selected].mean():.2f} ({selected.sum()} frames)")


def evaluate(name, root, rigs, gaps=False):
    flight = tii.load(name, root)
    if flight.labels is None or flight.ref is None:
        raise ValueError(f"{name} needs labelled corners and a reference trajectory")
    rig = gf.Rig.load(rigs / f"{tii.group(name)}.json")
    if name in rig.source.split("+"):
        raise ValueError(f"{name} was used to fit this rig")
    track = gf.run(
        flight.imu,
        rig,
        gf.start_state(flight, rig),
        cam_t=flight.cam_t,
        detections=flight.labels,
        gates=flight.gates,
        noise=tii.noise(name),
    )
    result = gf.score(track, flight.ref, rig)
    print(f"{name} ({result['n']} images, rig from {rig.source or 'unspecified'})")
    if gaps:
        gap_diagnostic(flight, rig, track)
    return np.array([result[k] for k in ("pos", "rot_deg", "vel", "pos_fast")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="directory containing raw/FLIGHT/")
    parser.add_argument("--rigs", required=True, type=Path, help="directory containing GROUP.json files")
    parser.add_argument("--gaps", action="store_true", help="also diagnose errors during gaps in visual updates")
    parser.add_argument("flights", nargs="*", default=FLIGHTS)
    args = parser.parse_args()
    scores = [evaluate(name, args.root, args.rigs, args.gaps) for name in args.flights]
    print("flight                    position (m)   attitude (deg)   velocity (m/s)   position above 3 m/s (m)")
    for label, (p, a, v, f) in zip([*args.flights, "Mean"], [*scores, np.mean(scores, axis=0)]):
        print(f"{label:25} {p:12.3f} {a:16.2f} {v:16.3f} {f:24.3f}")


if __name__ == "__main__":
    main()
