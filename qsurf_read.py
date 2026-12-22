"""qsurf_read.py grow|compare|null: does a Q-normal surface read the letters a known surface reads?

grow FIELDS REF REF_MAP OUT: seeds go on the reference surface REF (a tifxyz mesh, level-0 x, y, z, -1 where empty)
where REF_MAP (Studio's read of REF, 4 pixels a node) holds the most ink over about 1.6 mm, at least R nodes apart, and
a patch is grown from each with qsurf.grow and written to OUT as a tifxyz mesh, turned so its normal agrees with REF's
at the seed. Render and read each patch (render_face.py, read_studio.py) into OUT/maps/NAME.npy before compare.

compare OUT REF REF_MAP: every grown cell is matched to the nearest REF node within 4 voxels and the two reads are
correlated there (each cell's mean over its 4 x 4 pixels after a 9 px blur), with a control at a fixed 24 node shift.

null OUT REF REF_MAP: the same statistic with the matched REF nodes displaced by one random offset of 24 to 150 nodes
per draw (offsets landing on empty nodes drop those cells), and the observed r against the draws' 95th and 99th
percentiles.

usage: python qsurf_read.py grow core358/fields.zarr X5c.tifxyz X5c.npy read358 --r 80 --snap 0
       python qsurf_read.py compare read358 X5c.tifxyz X5c.npy
       python qsurf_read.py null read358 X5c.tifxyz X5c.npy
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.spatial import cKDTree

import qsurf

TOL = 4.0


def xgrid(d):
    return [tifffile.imread(Path(d) / f'{a}.tif').astype(np.float64) for a in 'zyx']


def gridnormal(Z, Y, X, r, c):
    P = np.stack([Z, Y, X], -1)
    return np.cross(P[r, c + 1] - P[r, c - 1], P[r + 1, c] - P[r - 1, c])


def cellmeans(m):
    b = gaussian_filter(m.astype(np.float32), 9 / 2.355)
    h, w = b.shape[0] // 4, b.shape[1] // 4
    return b[:4 * h, :4 * w].reshape(h, 4, w, 4).mean(axis=(1, 3))


def grow_cmd(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    F = qsurf.Fields(a.fields)
    XZ, XY, XX = xgrid(a.ref)
    valid = XZ > 0
    lo = 2 * F.o + 0.5
    inwin = valid.copy()
    for k, A in enumerate((XZ, XY, XX)):
        inwin &= (A > lo[k] + 2 * (a.r * qsurf.H + 8)) & (A < lo[k] + 2 * (F.n[k] - a.r * qsurf.H - 8))
    ink = cellmeans(np.load(a.ref_map))[:XZ.shape[0], :XZ.shape[1]]
    score = uniform_filter(np.where(valid, ink, 0.0), 41)       # mean ink over about 1.6 mm around each node
    score[~inwin] = -1
    seeds = []
    for idx in np.argsort(score, axis=None)[::-1]:
        r, c = np.unravel_index(idx, score.shape)
        if score[r, c] <= 0:
            break
        if all(max(abs(r - p), abs(c - q)) > a.r for p, q in seeds):
            seeds.append((int(r), int(c)))
        if len(seeds) == a.k:
            break
    rows = []
    for k, (r, c) in enumerate(seeds):
        s0 = np.array([XZ[r, c], XY[r, c], XX[r, c]])
        G = qsurf.grow(F, (s0 - lo) / 2.0, a.r, 'q', a.snap)
        P = 2.0 * G + lo
        ok = ~np.isnan(P[..., 0])
        if gridnormal(P[..., 0], P[..., 1], P[..., 2], a.r, a.r) @ gridnormal(XZ, XY, XX, r, c) < 0:
            P, ok = P[:, ::-1], ok[:, ::-1]
        name = f'{a.name}{k}'
        d = out / name
        d.mkdir()
        for j, ax in enumerate('zyx'):
            tifffile.imwrite(d / f'{ax}.tif', np.where(ok, P[..., j], -1.0).astype(np.float32))
        (d / 'meta.json').write_text(json.dumps(dict(format='tifxyz', type='seg', uuid=name, scale=[0.25, 0.25],
                                                     source='v3 Q-normal growth', seed_node=[r, c]), indent=1))
        rows.append(dict(name=name, seed_node=[r, c], seed_xyz=s0.round(1).tolist(), ink_score=round(float(score[r, c]), 4),
                         cells=int(ok.sum())))
        print(name, rows[-1], flush=True)
    (out / 'seeds.json').write_text(json.dumps(rows, indent=1))


def matched(out, row, tree, vi):
    Z, Y, X = xgrid(out / row['name'])
    ok = Z > 0
    cm_q = cellmeans(np.load(out / 'maps' / f"{row['name']}.npy"))
    dist, j = tree.query(np.stack([Z[ok], Y[ok], X[ok]], 1))
    cells = np.argwhere(ok)
    m = dist <= TOL
    qv = cm_q[cells[m, 0].clip(0, cm_q.shape[0] - 1), cells[m, 1].clip(0, cm_q.shape[1] - 1)]
    return ok, m, vi[j[m]], qv


def compare_cmd(a):
    out = Path(a.out)
    XZ, XY, XX = xgrid(a.ref)
    valid = XZ > 0
    vi = np.argwhere(valid)
    tree = cKDTree(np.stack([XZ[valid], XY[valid], XX[valid]], 1))
    cm_x = cellmeans(np.load(a.ref_map))
    res = []
    for row in json.loads((out / 'seeds.json').read_text()):
        ok, m, rc, qv = matched(out, row, tree, vi)
        xv = cm_x[rc[:, 0].clip(0, cm_x.shape[0] - 1), rc[:, 1].clip(0, cm_x.shape[1] - 1)]
        sh = (rc + 24).clip(0, np.array(cm_x.shape) - 1)
        xs = cm_x[sh[:, 0], sh[:, 1]]
        r = float(np.corrcoef(qv, xv)[0, 1]) if m.sum() > 50 else float('nan')
        rs = float(np.corrcoef(qv, xs)[0, 1]) if m.sum() > 50 else float('nan')
        res.append(dict(name=row['name'], cells=int(ok.sum()), matched=int(m.sum()), r=round(r, 4), control_r=round(rs, 4)))
        print(res[-1], flush=True)
    rr = np.array([x['r'] for x in res])
    summ = dict(patches=len(res), mean_r=round(float(np.nanmean(rr)), 4), min_r=round(float(np.nanmin(rr)), 4),
                mean_control_r=round(float(np.nanmean([x['control_r'] for x in res])), 4),
                matched_share=round(float(np.mean([x['matched'] / max(x['cells'], 1) for x in res])), 4))
    (out / 'compare.json').write_text(json.dumps(dict(patches=res, summary=summ), indent=1))
    print('SUMMARY', json.dumps(summ), flush=True)


def null_cmd(a):
    out = Path(a.out)
    XZ, XY, XX = xgrid(a.ref)
    valid = XZ > 0
    vi = np.argwhere(valid)
    tree = cKDTree(np.stack([XZ[valid], XY[valid], XX[valid]], 1))
    cm_x = cellmeans(np.load(a.ref_map))[:XZ.shape[0], :XZ.shape[1]]
    rng = np.random.default_rng(a.seed)
    res = []
    for row in json.loads((out / 'seeds.json').read_text()):
        _, _, rc, qv = matched(out, row, tree, vi)
        obs = float(np.corrcoef(qv, cm_x[rc[:, 0], rc[:, 1]])[0, 1])
        draws = []
        while len(draws) < a.n:
            ang = rng.uniform(0, 2 * np.pi)
            L = rng.uniform(24, 150)
            sh = np.rint(rc + L * np.array([np.cos(ang), np.sin(ang)])).astype(int)
            inside = (sh[:, 0] >= 0) & (sh[:, 0] < valid.shape[0]) & (sh[:, 1] >= 0) & (sh[:, 1] < valid.shape[1])
            inside[inside] = valid[sh[inside, 0], sh[inside, 1]]
            if inside.sum() < 0.5 * len(sh):
                continue
            draws.append(float(np.corrcoef(qv[inside], cm_x[sh[inside, 0], sh[inside, 1]])[0, 1]))
        d = np.array(draws)
        res.append(dict(name=row['name'], observed_r=round(obs, 4), null_p95=round(float(np.percentile(d, 95)), 4),
                        null_p99=round(float(np.percentile(d, 99)), 4), null_max=round(float(d.max()), 4),
                        null_mean=round(float(d.mean()), 4), above_p99=bool(obs > np.percentile(d, 99))))
        print(res[-1], flush=True)
    (out / 'null.json').write_text(json.dumps(dict(patches=res), indent=1))


def main():
    ap = argparse.ArgumentParser(description='read check of Q-normal surface patches against a known surface')
    sp = ap.add_subparsers(dest='cmd', required=True)
    g = sp.add_parser('grow')
    for arg in ('fields', 'ref', 'ref_map', 'out'):
        g.add_argument(arg)
    g.add_argument('--r', type=int, default=80, help='patch half width in cells of 4 voxels')
    g.add_argument('--snap', type=float, default=1.0, help='band snap reach in half-res voxels, 0 for none')
    g.add_argument('--k', type=int, default=3, help='patches')
    g.add_argument('--name', default='qs')
    for name in ('compare', 'null'):
        p = sp.add_parser(name)
        for arg in ('out', 'ref', 'ref_map'):
            p.add_argument(arg)
    sp.choices['null'].add_argument('--n', type=int, default=200)
    sp.choices['null'].add_argument('--seed', type=int, default=20261221)
    a = ap.parse_args()
    {'grow': grow_cmd, 'compare': compare_cmd, 'null': null_cmd}[a.cmd](a)


if __name__ == '__main__':
    main()
