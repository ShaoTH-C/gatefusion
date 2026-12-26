"""the same arithmetic as filter.py in compiled loops; used when numba is installed, checked against the numpy path in tests/test_fast.py"""

import numpy as np
from numba import njit


@njit(cache=True)
def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


@njit(cache=True)
def _exp(w):
    a2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2]
    K = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    if a2 < 1e-14:
        return np.eye(3) + K + K @ K / 2
    a = np.sqrt(a2)
    return np.eye(3) + np.sin(a) / a * K + (1 - np.cos(a)) / a2 * (K @ K)


@njit(cache=True)
def integrate(T, A, G, i, t, tc, p, v, R, ba, bg, am, wm):
    """IMU samples from filter time t to tc, each held over the interval that ends at its stamp; p, v, R, am, wm change in place"""
    n = len(T)
    g = np.array([0.0, 0.0, -9.81])
    j = min(i, n - 1)
    while t < tc:
        j = min(i, n - 1)
        te = min(T[j], tc) if i < n else tc
        h = te - t
        if h > 0:
            a = A[j] - ba
            w = G[j] - bg
            aw = R @ a + g
            p += v * h + aw * (h * h / 2)
            v += aw * h
            R[:, :] = R @ _exp(w * h)
            am += a * h
            wm += w * h
            t = te
        if i < n and T[i] <= te + 1e-12:
            i += 1
    return i, t, j


@njit(cache=True)
def spread(P, R0, am, wm, h, q):
    """F P F^T + Q over a span h; only the first 15 columns move"""
    F = np.eye(15)
    F[0, 3] = F[1, 4] = F[2, 5] = h
    X = -(R0 @ np.array([[0.0, -am[2], am[1]], [am[2], 0.0, -am[0]], [-am[1], am[0], 0.0]]))
    F[3:6, 6:9] = X * h
    F[0:3, 6:9] = X * (h * h / 2)
    F[3:6, 9:12] = -R0 * h
    F[0:3, 9:12] = -R0 * (h * h / 2)
    F[6:9, 6:9] = _exp(-wm * h)
    F[6, 12] = F[7, 13] = F[8, 14] = -h
    out = P.copy()
    out[:15, :] = F @ np.ascontiguousarray(P[:15, :])
    out[:, :15] = np.ascontiguousarray(out[:, :15]) @ np.ascontiguousarray(F.T)
    for k in range(12):
        out[3 + k, 3 + k] += q[k]
    return out


@njit(cache=True)
def _cx(a0, a1, a2, b0, b1, b2):
    return a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0


@njit(cache=True)
def predict(xyz, rows, gate, p, v, R, w, Rbc, tbc, lens, height, tr, dtd, n, i_td, i_m, i_g):
    """pixels (m, 2) and d pixel / d error state (m, 2, n); the column indices are -1 where a block is absent"""
    m = len(xyz)
    z = np.empty((m, 2))
    H = np.zeros((m, 2, n))
    fx, fy, cx, cy, k1, k2, k3, k4 = lens[0], lens[1], lens[2], lens[3], lens[4], lens[5], lens[6], lens[7]
    wn = np.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
    ka = kb = kc = 0.0
    if wn > 1e-12:
        ka, kb, kc = w[0] / wn, w[1] / wn, w[2] / wn
    vb0 = R[0, 0] * v[0] + R[1, 0] * v[1] + R[2, 0] * v[2]
    vb1 = R[0, 1] * v[0] + R[1, 1] * v[1] + R[2, 1] * v[2]
    vb2 = R[0, 2] * v[0] + R[1, 2] * v[1] + R[2, 2] * v[2]
    J = np.empty((2, 3))
    A = np.empty((2, 3))
    for i in range(m):
        dt = tr * (rows[i] / height - 0.5) + dtd
        d0 = xyz[i, 0] - p[0] - v[0] * dt
        d1 = xyz[i, 1] - p[1] - v[1] * dt
        d2 = xyz[i, 2] - p[2] - v[2] * dt
        a0 = R[0, 0] * d0 + R[1, 0] * d1 + R[2, 0] * d2
        a1 = R[0, 1] * d0 + R[1, 1] * d1 + R[2, 1] * d2
        a2 = R[0, 2] * d0 + R[1, 2] * d1 + R[2, 2] * d2
        th = wn * dt
        sn, cs = np.sin(th), 1 - np.cos(th)
        c0, c1, c2 = _cx(ka, kb, kc, a0, a1, a2)
        e0, e1, e2 = _cx(ka, kb, kc, c0, c1, c2)
        b0, b1, b2 = a0 - sn * c0 + cs * e0, a1 - sn * c1 + cs * e1, a2 - sn * c2 + cs * e2
        u0, u1, u2 = b0 - tbc[0], b1 - tbc[1], b2 - tbc[2]
        x = Rbc[0, 0] * u0 + Rbc[1, 0] * u1 + Rbc[2, 0] * u2
        y = Rbc[0, 1] * u0 + Rbc[1, 1] * u1 + Rbc[2, 1] * u2
        zz = Rbc[0, 2] * u0 + Rbc[1, 2] * u1 + Rbc[2, 2] * u2
        r = np.sqrt(x * x + y * y) + 1e-12
        t = np.arctan2(r, zz)
        q = t * t
        d = t * (1 + q * (k1 + q * (k2 + q * (k3 + q * k4))))
        ca, sa = x / r, y / r
        z[i, 0] = fx * d * ca + cx
        z[i, 1] = fy * d * sa + cy
        dd = 1 + q * (3 * k1 + q * (5 * k2 + q * (7 * k3 + q * 9 * k4)))
        rho = r * r + zz * zz
        t0, t1, t2 = ca * zz * dd / rho, sa * zz * dd / rho, -r * dd / rho
        dr = d / r
        J[0, 0] = fx * (t0 * ca + dr * sa * sa)
        J[0, 1] = fx * (t1 * ca - dr * ca * sa)
        J[0, 2] = fx * t2 * ca
        J[1, 0] = fy * (t0 * sa - dr * ca * sa)
        J[1, 1] = fy * (t1 * sa + dr * ca * ca)
        J[1, 2] = fy * t2 * sa
        for a in range(2):
            for j in range(3):
                A[a, j] = J[a, 0] * Rbc[j, 0] + J[a, 1] * Rbc[j, 1] + J[a, 2] * Rbc[j, 2]
            g0, g1, g2 = _cx(ka, kb, kc, A[a, 0], A[a, 1], A[a, 2])
            h0, h1, h2 = _cx(ka, kb, kc, g0, g1, g2)
            j0, j1, j2 = A[a, 0] + sn * g0 + cs * h0, A[a, 1] + sn * g1 + cs * h1, A[a, 2] + sn * g2 + cs * h2
            for j in range(3):
                hp = -(j0 * R[j, 0] + j1 * R[j, 1] + j2 * R[j, 2])
                H[i, a, j] = hp
                H[i, a, 3 + j] = hp * dt
                if i_g >= 0 and gate[i] >= 0:
                    H[i, a, i_g + 3 * gate[i] + j] = -hp
            H[i, a, 6], H[i, a, 7], H[i, a, 8] = _cx(j0, j1, j2, a0, a1, a2)
            if i_td >= 0:
                m0, m1, m2 = _cx(w[0], w[1], w[2], b0, b1, b2)
                n0, n1, n2 = _cx(ka, kb, kc, vb0, vb1, vb2)
                o0, o1, o2 = _cx(ka, kb, kc, n0, n1, n2)
                H[i, a, i_td] = (
                    A[a, 0] * (-m0 - (vb0 - sn * n0 + cs * o0))
                    + A[a, 1] * (-m1 - (vb1 - sn * n1 + cs * o1))
                    + A[a, 2] * (-m2 - (vb2 - sn * n2 + cs * o2))
                )
            if i_m >= 0:
                H[i, a, i_m], H[i, a, i_m + 1], H[i, a, i_m + 2] = _cx(J[a, 0], J[a, 1], J[a, 2], x, y, zz)
    return z, H


@njit(cache=True)
def _maha(e, H, P, r):
    """e^T (H P H^T + r I)^-1 e for every candidate: e (C, d), H (C, d, n)"""
    C, d = e.shape
    out = np.empty(C)
    for c in range(C):
        S = H[c] @ P @ H[c].T
        for i in range(d):
            S[i, i] += r
        out[c] = e[c] @ np.linalg.solve(S, e[c])
    return out


@njit(cache=True)
def score(cand, gid, uv, p, v, R, w, Rbc, tbc, lens, height, tr, dtd, n, i_td, i_m, i_g, P, r):
    """every candidate (C, k, 3) against the k corners uv of one detection: d2 (C,), pixels (C, k, 2), Jacobian (C, 2k, n)"""
    C, k = cand.shape[0], cand.shape[1]
    xyz = np.empty((C * k, 3))
    rows = np.empty(C * k)
    g = np.empty(C * k, np.int64)
    for c in range(C):
        for i in range(k):
            xyz[c * k + i] = cand[c, i]
            rows[c * k + i] = uv[i, 1]
            g[c * k + i] = gid[c]
    z, H = predict(xyz, rows, g, p, v, R, w, Rbc, tbc, lens, height, tr, dtd, n, i_td, i_m, i_g)
    z = z.reshape(C, k, 2)
    H = H.reshape(C, 2 * k, n)
    e = np.empty((C, 2 * k))
    for c in range(C):
        for i in range(k):
            e[c, 2 * i] = uv[i, 0] - z[c, i, 0]
            e[c, 2 * i + 1] = uv[i, 1] - z[c, i, 1]
    return _maha(e, np.ascontiguousarray(H[:, :, : P.shape[0]]), P, r), z, H


@njit(cache=True)
def update(
    uv,
    xyz,
    gate,
    z,
    Ha,
    have,
    p0,
    v0,
    R0,
    ba0,
    bg0,
    gyr,
    Rbc,
    tbc,
    lens,
    height,
    tr,
    P,
    S,
    shadow,
    i_m,
    i_g,
    s2,
    huber,
    cf,
):
    """two passes of the weighted update of a 15-state filter, then Joseph's form for P and, if shadow, for S with the same gain"""
    m = len(uv)
    ns = S.shape[0] if shadow else 15
    rows = uv[:, 1].copy()
    p, v, R, ba, bg = p0.copy(), v0.copy(), R0.copy(), ba0.copy(), bg0.copy()
    dx = np.zeros(15)
    hh = np.empty((2 * m, 15))
    e = np.empty(2 * m)
    Rn = np.empty(2 * m)
    w0 = np.empty(m)
    wt = np.empty(m)
    K = np.zeros((15, 2 * m))
    nis = rms = 0.0
    for it in range(2):
        if it > 0 or not have:
            z, Ha = predict(xyz, rows, gate, p, v, R, gyr - bg, Rbc, tbc, lens, height, tr, 0.0, ns, -1, i_m, i_g)
        for i in range(m):
            e[2 * i] = uv[i, 0] - z[i, 0]
            e[2 * i + 1] = uv[i, 1] - z[i, 1]
            hh[2 * i] = Ha[i, 0, :15]
            hh[2 * i + 1] = Ha[i, 1, :15]
        HP = hh @ P
        Sm = HP @ hh.T
        for i in range(m):
            a, b, c, d = (
                Sm[2 * i, 2 * i] + s2,
                Sm[2 * i, 2 * i + 1],
                Sm[2 * i + 1, 2 * i],
                Sm[2 * i + 1, 2 * i + 1] + s2,
            )
            ex, ey = e[2 * i], e[2 * i + 1]
            d2 = (ex * (d * ex - b * ey) + ey * (a * ey - c * ex)) / (a * d - b * c)
            wt[i] = min(1.0, huber / np.sqrt(max(d2, 1e-9)))
            Rn[2 * i] = Rn[2 * i + 1] = cf * s2 / wt[i]
        if it == 0:
            S0 = Sm.copy()
            for i in range(2 * m):
                S0[i, i] += cf * s2
            nis = e @ np.linalg.solve(S0, e)
            w0[:] = wt
            rms = np.sqrt((e * e).mean())
        for i in range(2 * m):
            Sm[i, i] += Rn[i]
        K = np.ascontiguousarray(np.linalg.solve(Sm, HP).T)
        dx = K @ (e + hh @ dx)
        p = p0 + dx[0:3]
        v = v0 + dx[3:6]
        R = R0 @ _exp(dx[6:9])
        ba = ba0 + dx[9:12]
        bg = bg0 + dx[12:15]
    KR = K * Rn
    IK = np.eye(15) - K @ hh
    Pa = IK @ P @ IK.T + KR @ K.T
    Pn = np.ascontiguousarray((Pa + Pa.T) / 2)
    Sn = Pn
    if shadow:
        IK = np.eye(ns)
        IK[:15] -= K @ np.ascontiguousarray(Ha).reshape(2 * m, ns)
        Sa = IK @ S @ IK.T
        Sa[:15, :15] += KR @ K.T
        Sn = np.ascontiguousarray((Sa + Sa.T) / 2)
    return p, v, R, ba, bg, Pn, Sn, nis, w0, rms
