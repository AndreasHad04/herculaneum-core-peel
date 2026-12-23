"""qsurf_eval.py FIELDS REFMESH OUT.json [--r R] [--seeds N] [--space S] [--rng N] [--arms q,phase,flat] [--snap REACH]:
patches grown by qsurf.py from nodes of a reference surface (a tifxyz mesh in level-0 voxels, here the winners' PHerc0358
surface X5c), scored against that surface.

Seeds are reference nodes at least R + 8 cells inside the v3 box, drawn in a fixed random order and kept at least SPACE
grid steps apart. Each arm grows a patch from the same seed: q (the Q normal, with the band snap of --snap), phase (the
phase gradient as normal) and flat (the seed's Q normal everywhere, a plane). Per patch: precision is the share of grown
cells within 4 voxels of the reference (subdivided to about 2 voxels), coverage the share of the reference nodes in the
seed's own square of the same footprint within 4 voxels of a grown cell, F their harmonic mean, and precision is also
reported by distance from the seed in bins of BIN cells.

A reference that holds many windings in one mesh (the published wraps of Paris 4) needs --own: a grown cell then counts
only near the part of the mesh around its seed, so a patch that climbs onto the next winding is a miss. --ref-div 4 is for
a mesh in the voxels of the full scan when the fields come from its level 2. A coarse mesh is refined to about 4 voxels.
usage: python qsurf_eval.py core358/fields.zarr X5c out.json --r 80 --arms q,phase,flat"""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy.spatial import cKDTree

import qsurf

TOL = 4.0


def refined(Z, Y, X, valid):
    """the mesh with a node about every 4 voxels, and its step"""
    d = np.sqrt(sum(np.diff(A, axis=1) ** 2 for A in (Z, Y, X)))[valid[:, 1:] & valid[:, :-1]]
    k = max(1, round(float(np.median(d)) / 4))
    if k == 1:
        return Z, Y, X, valid, float(np.median(d))
    h, w = Z.shape
    r, c = np.arange((h - 1) * k + 1) / k, np.arange((w - 1) * k + 1) / k
    i, j = np.minimum(r.astype(int), h - 2)[:, None], np.minimum(c.astype(int), w - 2)[None]
    a, b = r[:, None] - i, c[None] - j
    ok = valid[i, j] & valid[i + 1, j] & valid[i, j + 1] & valid[i + 1, j + 1]
    out = [np.where(ok, (1 - a) * (1 - b) * A[i, j] + a * (1 - b) * A[i + 1, j] + (1 - a) * b * A[i, j + 1] + a * b * A[i + 1, j + 1], -1.0) for A in (Z, Y, X)]
    return *out, ok, float(np.median(d)) / k


def main():
    ap = argparse.ArgumentParser(description='score qsurf.py patches against a reference surface')
    ap.add_argument('fields')
    ap.add_argument('ref')
    ap.add_argument('out')
    ap.add_argument('--r', type=int, default=40)
    ap.add_argument('--seeds', type=int, default=8)
    ap.add_argument('--space', type=int, help='least reference grid steps between seeds (default r)')
    ap.add_argument('--rng', type=int, default=20261221)
    ap.add_argument('--arms', default='q,phase')
    ap.add_argument('--snap', type=float, default=0.0)
    ap.add_argument('--bin', type=int, default=40, help='distance bin in cells for precision by distance')
    ap.add_argument('--ref-div', type=float, default=1.0, help='divide the coordinates of the reference by this')
    ap.add_argument('--own', action='store_true', help='score against the part of the reference around the seed only')
    a = ap.parse_args()
    arms = a.arms.split(',')
    space = a.space if a.space is not None else a.r
    F = qsurf.Fields(a.fields)
    xd = Path(a.ref)
    XZ, XY, XX = (tifffile.imread(xd / f'{c}.tif').astype(np.float64) for c in 'zyx')
    valid = XZ > 0
    if a.ref_div != 1:
        XZ, XY, XX = (np.where(valid, A / a.ref_div, A) for A in (XZ, XY, XX))
    XZ, XY, XX, valid, step = refined(XZ, XY, XX, valid)
    rs = round(a.r * 2 * qsurf.H / step) if a.own else a.r   # the half width of a patch in steps of the reference
    lo = 2 * F.o + 0.5
    inwin = valid.copy()
    for k, A in enumerate((XZ, XY, XX)):
        inwin &= (A > lo[k] + 2 * (a.r * qsurf.H + 8)) & (A < lo[k] + 2 * (F.n[k] - a.r * qsurf.H - 8))

    def mid(A, ax):
        return 0.5 * (np.take(A, range(A.shape[ax] - 1), axis=ax) + np.take(A, range(1, A.shape[ax]), axis=ax))
    def nodes(m):
        return np.stack([XZ[m], XY[m], XX[m]], 1)
    pts = [nodes(valid)]
    for ax in (0, 1):
        Z2, Y2, X2 = mid(XZ, ax), mid(XY, ax), mid(XX, ax)
        v2 = np.take(valid, range(valid.shape[ax] - 1), axis=ax) & np.take(valid, range(1, valid.shape[ax]), axis=ax)
        pts.append(np.stack([Z2[v2], Y2[v2], X2[v2]], 1))
    tree_x = None if a.own else cKDTree(np.concatenate(pts))
    cand = np.argwhere(inwin)
    rng = np.random.default_rng(a.rng)
    seeds = []
    for k in rng.permutation(len(cand)):
        r, c = cand[k]
        if all(max(abs(r - p), abs(c - q)) > space for p, q in seeds):
            seeds.append((r, c))
        if len(seeds) == a.seeds:
            break
    S = 2 * a.r + 1
    I, J = np.meshgrid(np.arange(S) - a.r, np.arange(S) - a.r, indexing='ij')
    ring = np.maximum(np.abs(I), np.abs(J)) // a.bin
    res = dict(r=a.r, cell_vx=2 * qsurf.H, tol_vx=TOL, rng=a.rng, arms=arms, snap=a.snap, bin_cells=a.bin, seeds=[])
    for r, c in seeds:
        s0 = np.array([XZ[r, c], XY[r, c], XX[r, c]])
        seed = (s0 - lo) / 2.0
        rr, cc = slice(max(r - rs, 0), r + rs + 1), slice(max(c - rs, 0), c + rs + 1)
        if a.own:   # 1.5 times the patch each way, in steps of the mesh: the seed's winding and nothing of the next one
            m, q = np.zeros_like(valid), round(1.5 * rs)
            m[max(r - q, 0):r + q + 1, max(c - q, 0):c + q + 1] = True
            tree_x = cKDTree(nodes(m & valid))
        patch = np.stack([XZ[rr, cc][valid[rr, cc]], XY[rr, cc][valid[rr, cc]], XX[rr, cc][valid[rr, cc]]], 1)
        row = dict(node=[int(r), int(c)], xyz=s0.round(1).tolist(), patch_nodes=int(len(patch)))
        for arm in arms:
            X = qsurf.grow(F, seed, a.r, arm, a.snap if arm == 'q' else 0.0)
            filled = ~np.isnan(X[..., 0])
            G0 = 2.0 * X[filled] + lo
            near = tree_x.query(G0)[0] <= TOL if len(G0) else np.zeros(0, bool)
            prec = float(np.mean(near)) if len(G0) else 0.0
            cov = float(np.mean(cKDTree(G0).query(patch)[0] <= TOL)) if len(G0) else 0.0
            f = 2 * prec * cov / (prec + cov) if prec + cov > 0 else 0.0
            by = {}
            for b in np.unique(ring[filled]):
                m = ring[filled] == b
                by[int(b)] = [int(m.sum()), round(float(near[m].mean()), 4)]
            row[arm] = dict(cells=int(filled.sum()), precision=round(prec, 4), coverage=round(cov, 4), f=round(f, 4),
                            precision_by_bin=by)
        res['seeds'].append(row)
        print('seed', row['node'], {m: (row[m]['cells'], row[m]['f']) for m in arms}, flush=True)
    res['summary'] = {m: dict(f=round(float(np.mean([s[m]['f'] for s in res['seeds']])), 4),
                              precision=round(float(np.mean([s[m]['precision'] for s in res['seeds']])), 4),
                              coverage=round(float(np.mean([s[m]['coverage'] for s in res['seeds']])), 4)) for m in arms}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print('summary', json.dumps(res['summary']), flush=True)


if __name__ == '__main__':
    main()
