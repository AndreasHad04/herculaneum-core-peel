#!/usr/bin/env python3
"""dedup.py: GrowPatch seeds grow the same core sheet more than once (a 2304 voxel core box can hold several times the
sheet area a 2 cm core can hold), so a reader or a rater would see one sheet many times. Each patch (tifxyz, box
local frame) is sampled at most BIN/2 vx apart by bilinear interpolation of its node grid, its points inside the box
binned into BIN vx cells. Largest patch first: a patch whose cells are already covered at SHARE or more is a duplicate,
otherwise it is kept and its cells plus one cell of margin become covered. Control before the run: a tilted plane moved 2 vx
along its normal must read covered (0.95 or more), moved 30 vx (the next sheet) not (0.05 or less). Pieces of radius 150 vx
of the five largest patches, moved 30 vx along their own normals, are reported too: in this core they land on the same
patch about half the time (layers about one winding apart inside one patch), so they cannot serve as the control. Writes OUT.json (kept, dropped, controls) and OUT.units.txt (PREFIX + kept patch names, one a line).
The x, y and z tifs hold volume coordinates (only meta.json's bbox is box local), so ORIGIN z,y,x moves them into the box.
usage: python dedup.py PATCHDIR PREFIX OUT.json ORIGIN [BOX 2304] [BIN 8] [SHARE 0.5]
"""
import json
import os
import sys

import numpy as np
import tifffile
from scipy.ndimage import map_coordinates

pd, prefix, out = sys.argv[1:4]
ORG = np.array([float(v) for v in sys.argv[4].split(',')], np.float64)
BOX = int(sys.argv[5]) if len(sys.argv) > 5 else 2304
BIN = int(sys.argv[6]) if len(sys.argv) > 6 else 8
SHARE = float(sys.argv[7]) if len(sys.argv) > 7 else 0.5
N = BOX // BIN + 3
OFF = np.array([(dz * N + dy) * N + dx for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], np.int64)


def samples(d, with_normals=False):
    X, Y, Z = [tifffile.imread(os.path.join(d, c + '.tif')).astype(np.float64) for c in 'xyz']
    ok = np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z) & ~((X == -1) & (Y == -1) & (Z == -1))
    sc = float(json.load(open(os.path.join(d, 'meta.json'))).get('scale', [0.05])[0])
    k = max(1, int(np.ceil((1.0 / sc) / (BIN / 2))))
    H, W = X.shape
    gy, gx = np.meshgrid(np.arange(0, (H - 1) * k + 1) / k, np.arange(0, (W - 1) * k + 1) / k, indexing='ij')
    c = np.stack([gy.ravel(), gx.ravel()])
    v = map_coordinates(ok.astype(np.float32), c, order=1) > 0.999
    P = np.stack([map_coordinates(np.where(ok, A, 0.0), c, order=1) for A in (Z, Y, X)], 1)[v] - ORG
    if not with_normals:
        return P
    G = np.stack([np.where(ok, A, np.nan) for A in (Z, Y, X)])     # local normal = cross product of the grid tangents
    t1, t2 = np.gradient(G, axis=1), np.gradient(G, axis=2)
    nrm = np.cross(t1, t2, axis=0)
    nrm /= np.linalg.norm(nrm, axis=0, keepdims=True) + 1e-9
    nrm = np.nan_to_num(nrm)
    Nl = np.stack([map_coordinates(nrm[i], c, order=1) for i in range(3)], 1)[v]
    Nl /= np.linalg.norm(Nl, axis=1, keepdims=True) + 1e-9
    return P, Nl


def cells(P):
    P = P[np.all((P >= 0) & (P < BOX), 1)]
    i = np.floor(P / BIN).astype(np.int64) + 1
    return np.unique((i[:, 0] * N + i[:, 1]) * N + i[:, 2])


def cover(c, cov):
    for o in OFF:
        cov[c + o] = True


names = sorted(n for n in os.listdir(pd) if os.path.exists(os.path.join(pd, n, 'x.tif')))
pts = {n: samples(os.path.join(pd, n)) for n in names}
C = {n: cells(p) for n, p in pts.items()}
order = sorted(names, key=lambda n: -len(C[n]))
ctl = {}
for n in order[:5]:   # a piece of radius 150 vx of each of the five largest, moved along its own local normals point by point
    big, nl = samples(os.path.join(pd, n), with_normals=True)
    inb = np.all((big >= 0) & (big < BOX), 1)
    big, nl = big[inb], nl[inb]
    sel = np.linalg.norm(big - np.median(big, 0), axis=1) < 150
    if sel.sum() < 100:
        continue
    cov0 = np.zeros(N ** 3, bool)
    cover(cells(big[sel]), cov0)
    ctl[n] = {f'shift_{s}vx': round(float(cov0[cc].mean()), 4) if len(cc) else None for s in (2, 30) for cc in [cells(big[sel] + s * nl[sel])]}
    # the whole patch against itself moved one winding: points within a cell of another part of the same patch
    covw = np.zeros(N ** 3, bool)
    cover(C[n], covw)
    ctl[n]['self_30vx_whole'] = round(float(covw[cells(big + 30 * nl)].mean()), 4)
# the real pieces stack layers about a winding apart (reported, not asserted), so the binning is checked on a tilted plane
g = np.stack(np.meshgrid(np.arange(-150, 150, 4.0), np.arange(-150, 150, 4.0), indexing='ij'), -1).reshape(-1, 2)
e1, e2 = np.array([0.6, 0.8, 0.0]), np.array([0.0, 0.0, 1.0])
pn = np.cross(e1, e2)
plane = BOX / 2 + g[:, :1] * e1 + g[:, 1:] * e2
covp = np.zeros(N ** 3, bool)
cover(cells(plane), covp)
ctl['plane'] = {f'shift_{s}vx': round(float(covp[cells(plane + s * pn)].mean()), 4) for s in (2, 30)}
assert ctl['plane']['shift_2vx'] >= 0.95 and ctl['plane']['shift_30vx'] <= 0.05, ctl
cov = np.zeros(N ** 3, bool)
kept, dropped = [], []
for n in order:
    c = C[n]
    if len(c) == 0:
        dropped.append(dict(patch=n, overlap=None, cells=0))
        continue
    ov = float(cov[c].mean())
    if ov >= SHARE:
        dropped.append(dict(patch=n, overlap=round(ov, 4), cells=int(len(c))))
        continue
    kept.append(dict(patch=n, overlap=round(ov, 4), cells=int(len(c))))
    cover(c, cov)
allc = sum(len(C[n]) for n in names)
keptc = sum(k['cells'] for k in kept)
rep = dict(patches=len(names), kept=len(kept), dropped=len(dropped), bin_vx=BIN, share=SHARE, controls=ctl,
           cells_all=int(allc), cells_kept=int(keptc), kept_list=kept, dropped_list=dropped)
json.dump(rep, open(out, 'w'), indent=0)
open(out.replace('.json', '.units.txt'), 'w').write(''.join(prefix + k['patch'] + '\n' for k in kept))
print('DEDUP', json.dumps({k: v for k, v in rep.items() if not k.endswith('_list')}), flush=True)
