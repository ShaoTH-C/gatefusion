import itertools
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

PERM = np.array(list(itertools.permutations(range(4))))


@dataclass
class Options:
    assoc: str = "hybrid"  # "maha": chi-square bound on the stacked innovation; "pixel": mean corner distance under a floor that grows with the gap;
    # "hybrid": maha, and the pixel floor once gates were detected but none accepted for t_fallback,
    # kept until maha accepts an image again
    t_fallback: float = 0.3  # s
    honest_bound: bool = False  # chi-square bound from the reported covariance (Noise.report "consider") instead of the gain covariance
    r0: float = 75.0  # px
    grow: float = 150.0  # px per second without a gate
    perm_px: float = 25.0  # above this the 24 corner orders are tried
    far: float = 15.0  # m
    chi2_p: float = 0.999
    margin: float = 9.0  # the runner-up has to be this much worse in d2
    floor: float = 10.0  # px, added to the pixel noise in the bound
    thin: int = 1  # use every thin-th image


def gate_orders(gates):
    """(G, 2, 4) corner indices in the order top-left, top-right, bottom-right, bottom-left seen from either side"""
    out = []
    for m in gates:
        o = np.argsort(-m[:, 2])
        a, b = o[0], o[1]
        c = min(o[2:], key=lambda i: np.linalg.norm(m[i, :2] - m[a, :2]))
        d = [i for i in o[2:] if i != c][0]
        out.append([[a, b, d, c], [b, a, c, d]])
    return np.array(out)


def _pixel(det, front, pr, gates, orders, lim, opt):
    uv, vis = det.uv, det.vis
    best = (lim, None)
    for m in front:
        d = np.linalg.norm(uv[:, None] - pr[m][None], axis=2) * vis[:, None]
        c = d[np.arange(4)[None], orders[m]].sum(1) / vis.sum()
        q = int(np.argmin(c))
        if c[q] < best[0]:
            best = (c[q], gates[m][orders[m][q]], m)
        if vis.all() and c[q] > opt.perm_px:
            c = d[np.arange(4)[None], PERM].sum(1) / 4
            q = int(np.argmin(c))
            if c[q] < min(best[0], opt.perm_px):
                best = (c[q], gates[m][PERM[q]], m)
    return best[1:] if best[1] is not None else None


_BOUND = {}


def _bound(p, dof):
    if (p, dof) not in _BOUND:
        _BOUND[p, dof] = float(chi2.ppf(p, dof))
    return _BOUND[p, dof]


def _d2(dets, cand, gid, kf, opt):
    """squared Mahalanobis distance of every candidate (C, 4, 3) for every detection, one projection call for all"""
    C = len(cand)
    r = kf.pixel_var() + opt.floor**2
    if kf.fast and kf.n == 15:
        out = [kf.score(cand[:, d.vis], gid, d.uv[d.vis], r, opt.honest_bound) for d in dets]
        return [o[0] for o in out], [o[1:] for o in out]
    ks = [int(d.vis.sum()) for d in dets]
    xyz = np.concatenate([cand[:, d.vis].reshape(-1, 3) for d in dets])
    rows = np.concatenate([np.tile(d.uv[d.vis, 1], C) for d in dets])
    z, Ha = kf.predict_points(xyz, rows, np.concatenate([np.repeat(gid, k) for k in ks]), reported=True)
    P = kf.cov if opt.honest_bound else kf.P
    out, pred, a = [], [], 0
    for d, k in zip(dets, ks):
        b = a + C * k
        zd = z[a:b].reshape(C, k, 2)
        Hd = Ha[a:b].reshape(C, 2 * k, Ha.shape[-1])
        e = (d.uv[d.vis][None] - zd).reshape(C, 2 * k)
        Hc = Hd if opt.honest_bound else Hd[:, :, : len(P)]
        S = Hc @ P @ Hc.transpose(0, 2, 1) + np.eye(2 * k) * r
        out.append(np.einsum("ci,ci->c", e, np.linalg.solve(S, e[:, :, None])[:, :, 0]))
        pred.append((zd, Hd))
        a = b
    return out, pred


def _pick(det, d2, cand, gid, bound, opt, pred):
    o = np.argsort(d2)
    if d2[o[0]] > bound:
        return None
    # the same corners in another order are the same hypothesis
    ref = cand[o[0]][det.vis]
    same = (np.abs(cand[:, det.vis] - ref) <= 1e-8 + 1e-5 * np.abs(ref)).all((1, 2))
    other = o[~same[o]]
    if len(other) and d2[other[0]] - d2[o[0]] < opt.margin:
        return None
    k = int(det.vis.sum())
    return cand[o[0]], gid[o[0]], (pred[0][o[0]], pred[1][o[0]].reshape(k, 2, -1))


def _maha(dets, front, gates, orders, kf, opt):
    cand = np.concatenate([gates[m][orders[m]] for m in front])
    gid = np.repeat(front, 2)
    out = []
    for det, d2, pr in zip(dets, *_d2(dets, cand, gid, kf, opt)):
        bound = _bound(opt.chi2_p, 2 * int(det.vis.sum()))
        c, g = cand, gid
        if d2.min() > bound and det.vis.all():
            c = np.concatenate([gates[m][PERM] for m in front])
            g = np.repeat(front, len(PERM))
            d2, pr = _d2([det], c, g, kf, opt)
            d2, pr = d2[0], pr[0]
        out.append(_pick(det, d2, c, g, bound, opt, pr))
    return out


def associate(dets, gates, kf, t_img, gap, opt=None, orders=None, fallback=False):
    """map corners for the detected gates of one image: uv (n, 2), xyz (n, 3), info; the filter stands at t_img + td

    info: seen, matched, gate (n,) map gate of each point, fallback (the pixel floor decided), pred (pixels and Jacobian of the
    accepted corners, or None). `fallback` is the runner's
    word that the hybrid rule has waited long enough."""
    opt = opt or Options()
    orders = gate_orders(gates) if orders is None else orders
    rig = kf.rig
    dets = [d for d in dets if d.vis.sum() >= 2]
    info = dict(seen=len(dets), matched=0, gate=np.zeros(0, int), fallback=False, pred=None)
    U, Q, Gi, Pr = [], [], [], []
    if dets:
        Xc = ((gates.reshape(-1, 3) - kf.p) @ kf.R - rig.t_bc) @ rig.R_bc
        pr = rig.lens.project(Xc).reshape(-1, 4, 2)
        Xc = Xc.reshape(-1, 4, 3)
        front = np.where((Xc[:, :, 2] > 0.02).all(1) & (np.linalg.norm(Xc.mean(1), axis=1) < opt.far))[0]
        rules = (
            ["pixel"]
            if opt.assoc == "pixel"
            else ["maha", "pixel"]
            if opt.assoc == "hybrid" and fallback
            else ["maha"]
        )
        for rule in rules if len(front) else []:
            if rule == "maha":
                found = _maha(dets, front, gates, orders, kf, opt)
            else:
                found = [_pixel(d, front, pr, gates, orders, opt.r0 + opt.grow * gap, opt) for d in dets]
            for d, X in zip(dets, found):
                if X is not None:
                    U.append(d.uv[d.vis])
                    Q.append(X[0][d.vis])
                    Gi.append(np.full(int(d.vis.sum()), X[1]))
                    if len(X) > 2:
                        Pr.append(X[2])
            if U:
                info["fallback"] = rule == "pixel" and opt.assoc == "hybrid"
                break
    info["matched"] = len(U)
    if not U:
        return np.zeros((0, 2)), np.zeros((0, 3)), info
    info["gate"] = np.concatenate(Gi)
    if len(Pr) == len(U):
        # the projection of the accepted corners at this state, for the first pass of the update
        info["pred"] = np.concatenate([q[0] for q in Pr]), np.concatenate([q[1] for q in Pr])
    return np.concatenate(U), np.concatenate(Q), info
