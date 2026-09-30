"""Tidy a hand-drawn trackway so every print sits on its own foot's side of the path.

Run from the hips_dont_lie folder:  uv run python fix_trackway.py

Keeps the four fossil prints (footprint1-4) exactly as recorded, restoring footprint4 to its
original orientation from git (commit fe2ec82). Takes the overall shape of the curve and the
spacing along it from the current footprint5-18 positions. Then, for each of footprint5-18:
  - uses the correct template (left foot = footprint1's mesh for odd prints, right foot =
    footprint2's mesh for even prints),
  - places it on its own foot's side of a smoothed centreline, at the fossil prints' half-gauge,
  - turns it to face along the path.
The prints are rigid copies of the templates, so only position and rotation change.

Run it once, after sketching or editing the curve by hand. It treats the current prints as a
rough sketch and smooths their centreline, so running it again on its own output smooths the
curve further and shifts the prints (by up to ~0.4 m on a tight bend).
"""
import struct
import subprocess
import numpy as np

STL = "stl/footprint{}.stl"
FOSSIL = (1, 2, 3, 4)
FOSSIL_COMMIT = "fe2ec82"          # last commit before the curve; holds the original footprint4


def read_stl(data):
    n = struct.unpack("<I", data[80:84])[0]
    assert len(data) == 84 + 50 * n, "expected a binary STL"
    rec = np.frombuffer(data[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n).copy()
    return data[:80], rec


def write_stl(path, header, rec):
    with open(path, "wb") as f:
        f.write(header + struct.pack("<I", len(rec)) + rec.tobytes())


def centroid(rec):
    return rec["v"].reshape(-1, 3).mean(0)


def rotate(rec, yaw, new_xy, old_xy):
    """Rigidly rotate a mesh about old_xy by yaw (radians) and move old_xy -> new_xy."""
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float64)
    out = rec.copy()
    v = rec["v"].astype(np.float64)
    shift = np.array([old_xy[0], old_xy[1], 0.0])
    out["v"] = ((v - shift) @ R.T + np.array([new_xy[0], new_xy[1], 0.0])).astype("<f4")
    out["n"] = (rec["n"].astype(np.float64) @ R.T).astype("<f4")
    return out


def smooth_polyline(P, iterations=4):
    """Chaikin corner-cutting; keeps both endpoints."""
    for _ in range(iterations):
        Q = [P[0]]
        for a, b in zip(P[:-1], P[1:]):
            Q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        Q.append(P[-1])
        P = np.array(Q)
    return P


def build_centreline(xy):
    """Smooth centreline from print centres: the fossil line through prints 1-4, then the
    hand-drawn curve. Returns a dict with the polyline, its arc length and headings, the fossil
    direction and half-gauge, and project(p) -> arc length / at(s) -> (point, heading)."""
    # fossil centreline (straight fit through prints 1-4) and half-gauge
    F = xy[:4]
    d0 = (F[2] - F[0]) + (F[3] - F[1])  # left and right strides, so the gauge doesn't tilt it
    d0 /= np.linalg.norm(d0)
    left0 = np.array([-d0[1], d0[0]])
    base = F.mean(0)
    offsets = (F - base) @ left0
    half_gauge = float(np.mean(np.abs(offsets - offsets.mean())))
    base = base + left0 * offsets.mean()

    # centreline: fossil line up to print 4, then midpoints of the hand-drawn prints, smoothed.
    # The fossil line is extended half a step past print 4 so smoothing doesn't bend it at print 4.
    fossil_pts = [base + d0 * ((p - base) @ d0) for p in F]
    half_step = 0.5 * np.mean(np.linalg.norm(np.diff(F, axis=0), axis=1))
    fossil_pts.append(fossil_pts[-1] + d0 * half_step)
    curve_pts = [0.5 * (xy[i] + xy[i + 1]) for i in range(4, 17)] + [xy[17] + 0.5 * (xy[17] - xy[16])]
    C = smooth_polyline(np.array(fossil_pts + curve_pts), iterations=5)
    seg = np.diff(C, axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(seg, axis=1))])
    heading = np.arctan2(seg[:, 1], seg[:, 0])

    def project(p):
        t = np.clip(np.einsum("ij,ij->i", p - C[:-1], seg) / np.einsum("ij,ij->i", seg, seg), 0, 1)
        k = int(np.argmin(np.linalg.norm(C[:-1] + seg * t[:, None] - p, axis=1)))
        return s[k] + t[k] * np.linalg.norm(seg[k])

    def at(sv):
        k = min(int(np.searchsorted(s, sv, side="right") - 1), len(seg) - 1)
        f = (sv - s[k]) / np.linalg.norm(seg[k])
        return C[k] + f * seg[k], heading[k]

    return dict(C=C, d0=d0, half_gauge=half_gauge, project=project, at=at)


def signed_offset(cl, p):
    """Sideways distance of point p from the centreline (+ = left of the direction of travel)."""
    q, h = cl["at"](cl["project"](p))
    return float((p - q) @ np.array([-np.sin(h), np.cos(h)]))


def main():
    files = {i: open(STL.format(i), "rb").read() for i in range(1, 19)}
    files[4] = subprocess.check_output(["git", "show", f"{FOSSIL_COMMIT}:stl/footprint4.stl"])
    hdr_L, tmpl_L = read_stl(files[1])
    hdr_R, tmpl_R = read_stl(files[2])
    xy = np.array([centroid(read_stl(files[i])[1])[:2] for i in range(1, 19)])
    cl = build_centreline(xy)
    d0, half_gauge, project, at = cl["d0"], cl["half_gauge"], cl["project"], cl["at"]

    for i in range(1, 19):
        if i in FOSSIL:
            if i == 4:
                open(STL.format(4), "wb").write(files[4])
            continue
        left = i % 2 == 1
        hdr, tmpl = (hdr_L, tmpl_L) if left else (hdr_R, tmpl_R)
        # the templates (footprint1/2) point along the fossil line's direction
        yaw0 = np.arctan2(d0[1], d0[0])
        p, h = at(project(xy[i - 1]))
        n = np.array([-np.sin(h), np.cos(h)])
        target = p + (1 if left else -1) * half_gauge * n
        rec = rotate(tmpl, h - yaw0, target, centroid(tmpl)[:2])
        write_stl(STL.format(i), hdr, rec)
    print(f"half-gauge from the fossil prints: {half_gauge * 100:.1f} cm; rewrote footprint4 (restored) and footprint5-18")


if __name__ == "__main__":
    main()
