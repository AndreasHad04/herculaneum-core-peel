"""qsurf.py FIELDS OUTDIR [--seeds FILE.npy] [--grid SP] [--r R] [--snap REACH] [--normal q|phase|flat] [--voxel-um UM]
[--name PREFIX]: surface patches grown in the tangent plane of winding surface model v3's Q head, for crumpled cores where
the phase field misleads.

FIELDS is a v3 fields.zarr (Q, band and phase at half resolution over the whole scroll, bbox_zyx of the run in .zattrs,
half-res voxel i sits at level-0 2 i + 0.5). The normal is the largest eigenvector of Q (traceless, stored as int8 over
127). A patch is a square grid of 2R+1 by 2R+1 cells of 4 level-0 voxels around its seed, filled wave by wave by
Manhattan distance from the seed. A new cell takes the mean of the predictions of its filled 4-neighbours (each
neighbour's position plus one cell along its frame axis), moves along its normal to the centroid of v3's band head within
REACH half-res voxels (0 turns this off), and takes the frame of its first neighbour, transported into its own tangent
plane. A cell stops, and is not retried, where the Q eigenvalue gap is under 0.05, where its predictions disagree by more
than one cell (two sheets meet), or near the box edge.

Seeds come from a .npy of level-0 z, y, x points, or from a grid every SP half-res voxels through the box interior: each
grid point moves along its normal (6 voxels either way) to the band maximum, and is kept where the band is 0.5 or more
and the eigenvalue gap 0.1 or more. Seeds grow strongest band first. A seed within 4 voxels of a kept patch is skipped,
and a patch with 40 percent or more of its cells within 3 voxels of kept patches, or with under 60 percent of its grid
filled, is dropped.

Each kept patch is a tifxyz mesh OUTDIR/PREFIXpNNN (x.tif, y.tif, z.tif in level-0 voxels, -1 where empty, scale 0.25),
and OUTDIR/patches.json lists them with seed, band, fill and area. --normal phase (the phase gradient) and flat (the
seed's normal everywhere) are the comparisons of the README.
usage: python qsurf.py core358/fields.zarr patches --grid 48 --r 80 --voxel-um 9.362 --name PHerc0358__qs"""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
import zarr
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

H = 2.0       # cell step in half-res voxels (4 level-0 voxels)
GAP = 0.05    # Q eigenvalue gap floor during growth
SPREAD = 1.0  # neighbour predictions must agree within SPREAD cells
SNAPSTEP = 0.25


class Fields:
    """v3's heads in the run's box: Q (int8) at once, band and phase gradients when first asked for"""
    def __init__(self, src):
        g = zarr.open(src, mode='r')
        self.src = src
        self.box = json.loads((Path(src) / '.zattrs').read_text())['bbox_zyx']
        o = [b // 2 for b in self.box[:3]]
        n = [(self.box[3 + k] - self.box[k]) // 2 for k in range(3)]
        self.o, self.n = np.array(o), np.array(n)
        self.sl = tuple(slice(o[k], o[k] + n[k]) for k in range(3))
        self.q = np.asarray(g['Q'][(slice(None),) + self.sl])
        self._g = None
        self._band = None
        self.flat_n = None

    def band(self):
        # the band head (sheet centre probability) averaged to half resolution, read in z slabs
        if self._band is None:
            g = zarr.open(self.src, mode='r')
            n, b0 = self.n, self.box
            band = np.zeros(tuple(n), np.float32)
            for z0 in range(0, n[0], 32):
                z1 = min(z0 + 32, n[0])
                blk = np.asarray(g['band'][b0[0] + 2 * z0:b0[0] + 2 * z1, b0[1]:b0[1] + 2 * n[1], b0[2]:b0[2] + 2 * n[2]])
                band[z0:z1] = blk.reshape(z1 - z0, 2, n[1], 2, n[2], 2).mean(axis=(1, 3, 5), dtype=np.float32) / 255.0
            self._band = band
        return self._band

    @property
    def g(self):
        if self._g is None:
            ph = np.asarray(zarr.open(self.src, mode='r')['phase'][self.sl], np.float32)
            self._g = [np.gradient(ph, axis=k).astype(np.float32) for k in range(3)]
        return self._g

    def sample(self, arrs, P):
        c = [P[:, 0], P[:, 1], P[:, 2]]
        out = []
        for a in arrs:
            v = map_coordinates(a, c, order=1, mode='nearest', output=np.float32)
            out.append(v / 127.0 if a.dtype == np.int8 else v)
        return np.stack(out, 1)

    def q_tensor(self, P):
        zz, yy, zy, zx, yx = self.sample(self.q, P).T
        return np.stack([np.stack([zz, zy, zx], 1), np.stack([zy, yy, yx], 1), np.stack([zx, yx, -zz - yy], 1)], 1)

    def normals(self, P, normal):
        if normal == 'flat':
            return np.repeat(self.flat_n[None], len(P), 0), np.ones(len(P), bool)
        if normal == 'q':
            w, V = np.linalg.eigh(self.q_tensor(P))
            return V[:, :, 2], (w[:, 2] - w[:, 1]) > GAP
        gv = self.sample(self.g, P)
        m = np.linalg.norm(gv, axis=1)
        return gv / np.maximum(m, 1e-9)[:, None], m > 1e-3

    def inside(self, P):
        return np.all((P >= 3) & (P <= self.n[None, :] - 4), axis=1)


def grow(F, seed, r, normal='q', snap=1.0):
    """the patch grid (2r+1, 2r+1, 3) in half-res box voxels, nan where empty"""
    S = 2 * r + 1
    X = np.full((S, S, 3), np.nan)
    U = np.zeros((S, S, 3))
    Vv = np.zeros((S, S, 3))
    dead = np.zeros((S, S), bool)
    n0, _ = F.normals(seed[None], 'q' if normal == 'flat' else normal)
    n0 = n0[0]
    F.flat_n = n0
    u0 = np.array([1.0, 0.0, 0.0]) - n0[0] * n0          # the scroll axis projected into the sheet is grid axis i
    if np.linalg.norm(u0) < 0.3:
        u0 = np.array([0.0, 1.0, 0.0]) - n0[1] * n0
    u0 /= np.linalg.norm(u0)
    X[r, r], U[r, r], Vv[r, r] = seed, u0, np.cross(n0, u0)
    I, J = np.meshgrid(np.arange(S) - r, np.arange(S) - r, indexing='ij')
    dist = np.abs(I) + np.abs(J)
    steps = ((1, 0), (-1, 0), (0, 1), (0, -1))
    for wave in range(1, 2 * r + 1):
        cells = np.argwhere((dist == wave) & ~dead)
        if len(cells) == 0:
            continue
        filled = ~np.isnan(X[..., 0])
        preds, srcs = [[] for _ in cells], [None] * len(cells)
        for di, dj in steps:
            ni, nj = cells[:, 0] - di, cells[:, 1] - dj
            okn = (ni >= 0) & (ni < S) & (nj >= 0) & (nj < S)
            okn[okn] = filled[ni[okn], nj[okn]]
            for k in np.where(okn)[0]:
                a, b = ni[k], nj[k]
                preds[k].append(X[a, b] + H * (di * U[a, b] + dj * Vv[a, b]))
                if srcs[k] is None:
                    srcs[k] = (a, b)
        keep = [k for k in range(len(cells)) if preds[k]]
        if not keep:
            continue
        P = np.array([np.mean(preds[k], 0) for k in keep])
        spread = np.array([max(np.linalg.norm(p - m) for p in preds[k]) for k, m in zip(keep, P)])
        nn, okf = F.normals(P, normal)
        if normal == 'q' and snap > 0:
            # move each new cell along its normal to the centroid of the band head within the snap reach
            offs = np.arange(-snap, snap + 1e-6, SNAPSTEP)
            cand = P[:, None, :] + offs[None, :, None] * nn[:, None, :]
            bv = map_coordinates(F.band(), cand.reshape(-1, 3).T, order=1, mode='nearest').reshape(len(P), len(offs))
            w = np.clip(bv, 0, None)
            s = (w * offs).sum(1) / np.maximum(w.sum(1), 1e-6)
            P = P + s[:, None] * nn
            nn, okf = F.normals(P, normal)
        good = okf & (spread <= SPREAD * H) & F.inside(P)
        for t, k in enumerate(keep):
            i, j = cells[k]
            if not good[t]:
                dead[i, j] = True
                continue
            a, b = srcs[k]
            u = U[a, b] - (U[a, b] @ nn[t]) * nn[t]
            nu = np.linalg.norm(u)
            if nu < 1e-6:
                dead[i, j] = True
                continue
            u /= nu
            v = np.cross(nn[t], u)
            if v @ Vv[a, b] < 0:
                v = -v
            X[i, j], U[i, j], Vv[i, j] = P[t], u, v
    return X


def grid_seeds(F, sp, margin):
    """grid points through the box interior moved to the band maximum along their normal: seeds, band, kept mask"""
    band = F.band()
    axes = [np.arange(margin, F.n[k] - margin + 1, sp) for k in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3).astype(np.float64)
    return snap_seeds(F, grid, band)


def snap_seeds(F, pts, band):
    nn, _ = F.normals(pts, 'q')
    offs = np.arange(-6, 7, dtype=np.float64)
    cand = pts[:, None, :] + offs[None, :, None] * nn[:, None, :]
    bv = map_coordinates(band, cand.reshape(-1, 3).T, order=1, mode='nearest').reshape(len(pts), len(offs))
    best = bv.argmax(1)
    seeds = cand[np.arange(len(pts)), best]
    sband = bv[np.arange(len(pts)), best]
    ev = np.linalg.eigvalsh(F.q_tensor(seeds))
    keep = (sband >= 0.5) & (ev[:, 2] - ev[:, 1] >= 0.1) & F.inside(seeds)
    return seeds, sband, keep


def main():
    ap = argparse.ArgumentParser(description='Q-normal surface patches from a winding surface model v3 run')
    ap.add_argument('fields')
    ap.add_argument('out')
    ap.add_argument('--seeds', help='.npy of level-0 z, y, x seed points (default: a grid through the box)')
    ap.add_argument('--grid', type=int, default=48, help='grid spacing in half-res voxels')
    ap.add_argument('--r', type=int, default=80, help='patch half width in cells of 4 voxels')
    ap.add_argument('--margin', type=int, help='grid margin in half-res voxels (default 2 r + 8, so a patch fits in the box)')
    ap.add_argument('--snap', type=float, default=1.0, help='band snap reach in half-res voxels, 0 for none')
    ap.add_argument('--normal', choices=('q', 'phase', 'flat'), default='q')
    ap.add_argument('--min-fill', type=float, default=0.6)
    ap.add_argument('--voxel-um', type=float, default=9.362)
    ap.add_argument('--name', default='qs')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    F = Fields(a.fields)
    lo = 2 * F.o + 0.5
    margin = a.margin if a.margin is not None else int(a.r * H + 8)
    if a.seeds:
        seeds, sband, keep = snap_seeds(F, (np.load(a.seeds).astype(np.float64) - lo) / 2.0, F.band())
    else:
        seeds, sband, keep = grid_seeds(F, a.grid, margin)
    print('seeds', len(seeds), 'kept', int(keep.sum()), 'band median', round(float(np.median(sband)), 3), flush=True)
    accepted, rows, cloud = [], [], None
    for i in np.argsort(-sband):
        if not keep[i]:
            continue
        if cloud is not None and cloud.query(seeds[i])[0] <= 4.0:
            continue
        X = grow(F, seeds[i], a.r, a.normal, a.snap)
        filled = ~np.isnan(X[..., 0])
        fill = float(filled.mean())
        if fill < a.min_fill:
            continue
        P = X[filled]
        if cloud is not None and np.mean(cloud.query(P)[0] <= 3.0) >= 0.4:
            continue
        name = f'{a.name}p{len(accepted):03d}'
        d = out / name
        d.mkdir()
        L0 = 2.0 * X + lo
        for j, ax in enumerate('zyx'):
            tifffile.imwrite(d / f'{ax}.tif', np.where(filled, L0[..., j], -1.0).astype(np.float32))
        area = float(filled.sum()) * (4 * a.voxel_um / 1e4) ** 2
        (d / 'meta.json').write_text(json.dumps(dict(format='tifxyz', type='seg', uuid=name, scale=[0.25, 0.25],
                                                     source='v3 Q-normal growth'), indent=1))
        accepted.append(P)
        cloud = cKDTree(np.concatenate(accepted))
        rows.append(dict(name=name, seed_level0=(2 * seeds[i] + lo).round(1).tolist(), band=round(float(sband[i]), 3),
                         fill=round(fill, 4), cells=int(filled.sum()), area_cm2=round(area, 4)))
        print(rows[-1], flush=True)
    (out / 'patches.json').write_text(json.dumps(dict(box=F.box, r=a.r, grid=a.grid, margin=margin, snap=a.snap,
                                                      normal=a.normal, patches=rows), indent=1))
    print('patches', len(rows), 'area_cm2', round(sum(r['area_cm2'] for r in rows), 3), flush=True)


if __name__ == '__main__':
    main()
