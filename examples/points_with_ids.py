"""Image points whose identity is known, such as tags with ids: no gates, no matching, no network."""

import dataclasses

import numpy as np

import gatefusion as gf
from gatefusion.synth import Truth, demo_course, synth

rng = np.random.default_rng(0)
rig, gates, path = demo_course(T=5.0)
rig = dataclasses.replace(rig, tr=0.0)  # global shutter
truth = Truth(path, rig)
imu, cam_t, _ = synth(path, rig, gates, cam_rate=30, noise=gf.Noise(), seed=0, truth=truth)

# 80 tags on a round wall, the row is the id
a = rng.uniform(0, 2 * np.pi, 80)
tags = np.c_[9 * np.cos(a), 9 * np.sin(a), rng.uniform(0, 5, 80)]


def tag_detector(t):
    """ids and pixels for the image stamped t"""
    p, _, R = truth.pose(np.array([t + rig.td]))
    X = ((tags - p) @ R[0] - rig.t_bc) @ rig.R_bc
    uv = rig.lens.project(X) + rng.normal(0, 1, (len(tags), 2))
    seen = (X[:, 2] > 0.3) & (uv > 0).all(1) & (uv < [rig.lens.width, rig.lens.height]).all(1)
    return np.nonzero(seen)[0], uv[seen]


observations = []
for t in cam_t:
    ids, uv = tag_detector(t)
    observations.append(gf.PointObs(t, uv, tags[ids]))

p, R, v = path.at(cam_t[0])
start = gf.State(cam_t[0], p[0], v[0], R[0] @ rig.R_rb)
track = gf.run_points(imu, rig, start, observations)
s = gf.score(track, path, rig)
print(
    f"{s['pos']:.3f} m, {s['rot_deg']:.2f} deg, {s['vel']:.3f} m/s with {track.n_used.mean():.0f} tags per image"
)
