"""flatten.py MESHDIR OUTDIR [ITERS] [K]: a face mesh from face2mesh.py lies on its slab's planar grid, a projection of a
curved sheet onto that plane, which bends and unevens the text rows. Its valid nodes are flattened as rigidly as possible
(local/global ARAP parameterisation, Liu et al. 2008: cotangent weights, per-triangle best rotation by SVD, the Laplacian
factorised once, started from the planar grid) on every K-th node (default 4). The regular grid of the flat plane is then
mapped back to fractional node coordinates, where the full-resolution x, y, z grids and the face mask are interpolated
(order 1), so one canvas pixel is one voxel along the sheet. Prints the edge stretch (flat length over 3D length) before
and after.
usage: python flatten.py faces/PHerc0358__fmply3380bdown00 flat/PHerc0358__fmply3380bdown00F 20 4"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import tifffile
from scipy.interpolate import LinearNDInterpolator
from scipy.sparse.linalg import splu

mdir, odir = Path(sys.argv[1]), Path(sys.argv[2])
ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else 20
K = int(sys.argv[4]) if len(sys.argv) > 4 else 4
meta = json.loads((mdir / 'meta.json').read_text())
X, Y, Z = (tifffile.imread(str(mdir / f'{c}.tif')).astype(np.float64) for c in 'xyz')
sc = float(meta['scale'][0])
face = np.load(mdir / 'face.npy') if (mdir / 'face.npy').exists() else None
valid = (X != -1) & np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)
full_valid = valid
Xs, Ys, Zs = X[::K, ::K], Y[::K, ::K], Z[::K, ::K]
vs = full_valid[::K, ::K]
gh, gw = vs.shape
idx = -np.ones(vs.shape, np.int64)
idx[vs] = np.arange(int(vs.sum()))
P = np.stack([Xs[vs], Ys[vs], Zs[vs]], -1)
n = len(P)
q = vs[:-1, :-1] & vs[1:, :-1] & vs[:-1, 1:] & vs[1:, 1:]
a, b, c, d = idx[:-1, :-1][q], idx[:-1, 1:][q], idx[1:, :-1][q], idx[1:, 1:][q]
T = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
ii, jj = np.nonzero(vs)
U0 = np.stack([jj * K / sc, ii * K / sc], -1).astype(np.float64)          # the planar canvas (px), the starting point
p0, p1, p2 = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
e1, e2 = p1 - p0, p2 - p0
l1 = np.linalg.norm(e1, axis=1)
keep = (l1 > 1e-9) & (np.linalg.norm(np.cross(e1, e2), axis=1) > 1e-9)
T, p0, p1, p2, e1, e2, l1 = T[keep], p0[keep], p1[keep], p2[keep], e1[keep], e2[keep], l1[keep]
x1 = np.stack([l1, np.zeros_like(l1)], -1)                         # each triangle in its own isometric 2D frame
x2 = np.stack([(e1 * e2).sum(1) / l1, np.linalg.norm(np.cross(e1, e2), axis=1) / l1], -1)
Xl = np.stack([np.zeros_like(x1), x1, x2], 1)                      # (t, 3, 2)


def cot(u, v):
    return (u * v).sum(1) / np.maximum(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]), 1e-12)


W = np.stack([cot(Xl[:, 0] - Xl[:, 2], Xl[:, 1] - Xl[:, 2]),    # opposite vertex 2: edge (0, 1)
              cot(Xl[:, 1] - Xl[:, 0], Xl[:, 2] - Xl[:, 0]),    # opposite vertex 0: edge (1, 2)
              cot(Xl[:, 2] - Xl[:, 1], Xl[:, 0] - Xl[:, 1])], 1)  # opposite vertex 1: edge (2, 0)
W = np.clip(W, 1e-3, None) / 2
E = [(0, 1), (1, 2), (2, 0)]
rows, cols, vals = [], [], []
for k, (s, t) in enumerate(E):
    i, j, w = T[:, s], T[:, t], W[:, k]
    rows += [i, j, i, j]
    cols += [j, i, i, j]
    vals += [-w, -w, w, w]
L = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
L = L + sp.identity(n, format='csr') * 1e-8
pin = n // 2
L = L.tolil()
L[pin, :] = 0
L[pin, pin] = 1.0
lu = splu(L.tocsc())


def stretch(Uc):
    rs = []
    for s, t in E:
        fl = np.linalg.norm(Uc[T[:, t]] - Uc[T[:, s]], axis=1)
        d3 = np.linalg.norm(P[T[:, t]] - P[T[:, s]], axis=1)
        rs.append(fl / np.maximum(d3, 1e-9))
    r = np.concatenate(rs)
    return dict(median=round(float(np.median(r)), 4), p5=round(float(np.percentile(r, 5)), 4),
                p95=round(float(np.percentile(r, 95)), 4), mad=round(float(np.median(np.abs(r - 1))), 4))


U = U0.copy()
before = stretch(U)
for it in range(ITERS):
    Ut = U[T]                                                       # (t, 3, 2)
    S = np.zeros((len(T), 2, 2))
    for k, (s, t) in enumerate(E):
        du, dx = Ut[:, s] - Ut[:, t], Xl[:, s] - Xl[:, t]
        S += W[:, k, None, None] * du[:, :, None] * dx[:, None, :]
    Us, _, Vt = np.linalg.svd(S)
    R = Us @ Vt
    neg = np.linalg.det(R) < 0
    Us[neg, :, 1] *= -1
    R[neg] = Us[neg] @ Vt[neg]
    rhs = np.zeros((n, 2))
    for k, (s, t) in enumerate(E):
        v = W[:, k, None] * np.einsum('tij,tj->ti', R, Xl[:, s] - Xl[:, t])
        np.add.at(rhs, T[:, s], v)
        np.add.at(rhs, T[:, t], -v)
    rhs[pin] = U[pin]
    U = np.stack([lu.solve(rhs[:, 0]), lu.solve(rhs[:, 1])], -1)
after = stretch(U)
flip = None
Ut = U[T]
cr = (Ut[:, 1, 0] - Ut[:, 0, 0]) * (Ut[:, 2, 1] - Ut[:, 0, 1]) - (Ut[:, 1, 1] - Ut[:, 0, 1]) * (Ut[:, 2, 0] - Ut[:, 0, 0])
flip = int((np.sign(cr) != np.sign(np.median(cr))).sum())
U -= U.min(0)
step = 1.0 / sc
nh, nw = int(np.ceil(U[:, 1].max() / step)) + 1, int(np.ceil(U[:, 0].max() / step)) + 1
gv, gu = np.mgrid[0:nh, 0:nw]
tgt = np.stack([gu.ravel() * step, gv.ravel() * step], -1)
from scipy.ndimage import map_coordinates  # noqa: E402
inv = LinearNDInterpolator(U, np.stack([ii * K, jj * K], -1).astype(np.float64))
fr = inv(tgt)
fin = np.isfinite(fr).all(1)
coords = np.where(fin[:, None], fr, 0.0).T
vals = [map_coordinates(np.where(full_valid, A, 0.0), coords, order=1, mode='constant') for A in (X, Y, Z)]
vw = map_coordinates(full_valid.astype(np.float64), coords, order=1, mode='constant')
fw = map_coordinates(face.astype(np.float64), coords, order=1, mode='constant') if face is not None else np.zeros(len(tgt))
out = np.full((len(tgt), 4), np.nan)
good = fin & (vw > 0.999)
for k in range(3):
    out[good, k] = vals[k][good]
out[good, 3] = fw[good]
out = out.reshape(nh, nw, 4)
ok = np.isfinite(out[..., :3]).all(-1)
odir.mkdir(parents=True, exist_ok=False)
for k, ch in enumerate('xyz'):
    a = np.where(ok, out[..., k], -1.0).astype(np.float32)
    tifffile.imwrite(odir / f'{ch}.tif', a)
fm = ok & (np.nan_to_num(out[..., 3]) >= 0.5)
np.save(odir / 'face.npy', fm)
m2 = dict(meta)
m2.update(uuid=odir.name, flattened=dict(source=str(mdir.name), method='ARAP local/global, cotangent weights', iters=ITERS,
                                         stretch_planar=before, stretch_flat=after, flipped_triangles=flip,
                                         face_nodes_in=int(face.sum()) if face is not None else None, face_nodes_out=int(fm.sum()), subgrid_k=K))
(odir / 'meta.json').write_text(json.dumps(m2, indent=1))
print(json.dumps(dict(k=K, nodes=n, triangles=int(len(T)), grid_in=[gh, gw], grid_out=[nh, nw], stretch_planar=before,
                      stretch_flat=after, flipped=flip, face_in=int(face.sum()) if face is not None else None,
                      face_out=int(fm.sum()))))
