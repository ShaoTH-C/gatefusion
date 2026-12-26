"""A drone on a made-up course: noisy IMU, noisy gate corners, no dataset and no network."""

import gatefusion as gf
from gatefusion.synth import demo_course, synth

rig, gates, truth = demo_course(T=5.0)
imu, cam_t, detections = synth(truth, rig, gates, cam_rate=30, noise=gf.Noise(), seed=1)

p, R, v = truth.at(cam_t[0])
start = gf.State(cam_t[0], p[0], v[0], R[0] @ rig.R_rb)

for name, r in (
    ("sensor timing modelled", rig),
    ("camera delay and row time ignored", rig.ablate(td=False, tr=False)),
):
    track = gf.run(imu, r, start, cam_t=cam_t, detections=detections, gates=gates)
    s, h = gf.score(track, truth, r), track.health
    print(
        f"{name}: {s['pos']:.3f} m, {s['rot_deg']:.2f} deg, {s['vel']:.3f} m/s, {h['gates_matched']} of {h['gates_seen']} gates matched"
    )
