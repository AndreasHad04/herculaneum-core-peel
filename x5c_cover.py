"""x5c_cover.py UNITDIR MESHDIR REFDIR: a reader-free check on PHerc0358. Do the peeled faces lie on the winners' surface X5c?
Face points are rebuilt exactly as peel.py sampled them (render_tifxyz.Surface, normal_mode nearest, layer k at p + (k - 48) n),
at the peel stride. A point is on X5c when its nearest X5c node is within 4 vx and its distance to that node's tangent plane
is 2 vx or less (X5c nodes are 4 vx apart). Also: the share of X5c nodes inside this slab that some face recovers, and the
14 winners' signs (X5_signs_zone.json xyz_centre) against the faces.
REFDIR holds the winners' X5c.tifxyz and X5_signs_zone.json (github.com/l-pommeret/PHerc0358-first-letters, CC BY-NC 4.0).
usage: python x5c_cover.py peel/ply3380b slabs/PHerc0358/ply3380b ref358"""
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_tifxyz as rt  # noqa: E402

HALF, STRIDE, UM = 48, 2, 9.362
udir, mdir, G = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

meta = json.loads((mdir / 'meta.json').read_text())
X, Y, Z = (tifffile.imread(str(mdir / f'{c}.tif')) for c in 'xyz')
sc = meta['scale']
sc = (float(sc[0]), float(sc[1])) if isinstance(sc, (list, tuple)) else (float(sc), float(sc))
surf = rt.Surface(X, Y, Z, sc, normal_mode='nearest', px_shift=0.0)
fp = json.loads((udir / 'facepeel.json').read_text())
D, H, W = fp['thick_shape']
HALF = (D - 1) // 2                                   # the peel's own half, 48 by default
assert (D, H, W) == (2 * HALF + 1, surf.H, surf.W), (fp['thick_shape'], surf.H, surf.W)
r = np.arange(0, H, STRIDE)
c = np.arange(0, W, STRIDE)
gy, gx = surf.grid_coords(0, H, 0, W)
gy, gx = gy[r], gx[c]
P, ok = rt.bilerp(surf.P, surf.valid, gy, gx)
N, nok = surf.normals(gy, gx)
ok &= nok
print('canvas', H, W, 'stride grid', P.shape[:2], 'ok', int(ok.sum()), flush=True)

XT = np.stack([tifffile.imread(str(G / f'X5c.tifxyz/{k}.tif')).astype(np.float64) for k in 'xyz'], -1)
xv = (XT[..., 0] != -1) & np.isfinite(XT).all(-1)
gn = np.full(XT.shape, np.nan)
du = XT[1:-1, 2:] - XT[1:-1, :-2]
dv = XT[2:, 1:-1] - XT[:-2, 1:-1]
cr = np.cross(du, dv)
nv = np.linalg.norm(cr, axis=-1)
gn[1:-1, 1:-1] = cr / np.maximum(nv, 1e-9)[..., None]
nok_x = xv & np.isfinite(gn).all(-1)
nok_x[1:-1, 1:-1] &= xv[1:-1, 2:] & xv[1:-1, :-2] & xv[2:, 1:-1] & xv[:-2, 1:-1] & (nv > 1e-9)
xs, xn = XT[nok_x], gn[nok_x]
tree = cKDTree(xs)
print('X5c nodes with normals', len(xs), flush=True)


def on_x5c(q):
    d, i = tree.query(q, distance_upper_bound=4.0)
    hit = np.isfinite(d)
    t = np.full(len(q), np.inf)
    t[hit] = np.abs(((q[hit] - xs[i[hit]]) * xn[i[hit]]).sum(-1))
    return t <= 2.0


faces, allq, allf = {}, [], []
for u in sorted(p for p in udir.iterdir() if p.is_dir() and '__fp' in p.name):
    h = np.load(u / 'height.npy')
    assert h.shape == ok.shape, (u.name, h.shape, ok.shape)
    m = np.isfinite(h) & ok
    q = P[m] + (h[m] - HALF)[:, None] * N[m]
    hit = on_x5c(q)
    px = STRIDE * STRIDE
    faces[u.name] = dict(points=int(m.sum()), on_x5c=int(hit.sum()), share=round(float(hit.mean()) if len(hit) else 0.0, 4),
                         on_cm2=round(int(hit.sum()) * px * (UM / 1e4) ** 2, 4))
    allq.append(q)
    allf.append(np.full(len(q), len(faces) - 1))
names = list(faces)
allq, allf = np.concatenate(allq), np.concatenate(allf)
ftree = cKDTree(allq)

# X5c nodes inside this slab: nearest slab-centre point within 6 vx laterally and the normal offset within 48 vx
ctree = cKDTree(P[ok])
Pn, Nn = P[ok], N[ok]
dc, j = ctree.query(xs, distance_upper_bound=HALF + 2.0)   # bounded: an oblique plane made unbounded queries take hours
near = np.isfinite(dc)                                      # a node farther than HALF + 2 fails the offset or lateral limit
j = np.where(near, j, 0)
off = ((xs - Pn[j]) * Nn[j]).sum(-1)
lat = np.linalg.norm(xs - Pn[j] - off[:, None] * Nn[j], axis=-1)
inslab = near & (np.abs(off) <= HALF - 1) & (lat <= 6.0)
dq, iq = ftree.query(xs[inslab], distance_upper_bound=2.5)
rec = np.isfinite(dq)
by_face = np.bincount(allf[iq[rec]], minlength=len(names))
top = sorted(((int(n), names[k]) for k, n in enumerate(by_face) if n), reverse=True)[:8]

zone = json.loads((G / 'X5_signs_zone.json').read_text())
signs = []
for s in zone['signs']:
    p = np.asarray(s['xyz_centre'], float)
    _, jj = ctree.query(p)
    o = float(((p - Pn[jj]) * Nn[jj]).sum())
    la = float(np.linalg.norm(p - Pn[jj] - o * Nn[jj]))
    d, k = ftree.query(p)
    signs.append(dict(n=s['n'], row=s['row'], slab_offset=round(o, 1), lateral=round(la, 1), nearest_face=names[allf[k]],
                      dist=round(float(d), 2)))

res = dict(unit=udir.name, x5c_nodes_in_slab=int(inslab.sum()), recovered=int(rec.sum()),
           recovered_share=round(float(rec.mean()) if rec.size else 0.0, 4), recovered_by_face_top=top,
           faces=dict(sorted(faces.items(), key=lambda kv: -kv[1]['on_x5c'])[:12]), signs=signs)
out = Path(f'x5c_cover_{udir.name}.json')
out.write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != 'faces'}, indent=None)[:3000])
for k, v in list(res['faces'].items())[:8]:
    print(k, v)
print('wrote', out)
