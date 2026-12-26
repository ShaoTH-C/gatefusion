"""Paired camera timing ablations on a simulated circular course."""

import csv
from pathlib import Path

import gatefusion as gf
from gatefusion.synth import Truth, demo_course, synth

OUTPUT = Path(__file__).with_name("timing.csv")


def compare(speed, seeds=range(5)):
    rig, gates, path = demo_course(T=5.0, speed=speed)
    truth = Truth(path, rig)
    ref = truth.reference()
    models = {
        "stamp": rig.ablate(td=False, tr=False),
        "center": rig.ablate(tr=False),
        "row": rig,
    }
    for seed in seeds:
        imu, cam_t, observations = synth(path, rig, gates, cam_rate=30, noise=gf.Noise(), seed=seed, truth=truth)
        p, rotation, v = ref.at(cam_t[0])
        x0 = gf.State(cam_t[0], p[0], v[0], rotation[0] @ rig.R_rb)
        for name, model in models.items():
            track = gf.run(imu, model, x0, cam_t=cam_t, detections=observations, gates=gates)
            scores = gf.score(track, ref, model)
            yield (
                speed,
                seed,
                name,
                scores["n"],
                track.health["updated"],
                round(scores["pos"], 8),
                round(scores["vel"], 8),
                round(scores["rot_deg"], 8),
            )


def main():
    rows = []
    for speed in range(3, 14, 2):
        rows.extend(compare(speed))
        print(f"{speed:2d} m/s   {len(rows)} runs complete", flush=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("speed_mps", "seed", "model", "frames", "updates", "pos_m", "vel_mps", "rot_deg"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
