"""mapcmp.py UNITDIR MESHDIR FACE REFDIR REFMAP FACEMAP [ORIGMAP]: at the 3D points where a peeled face lies on the
winners' PHerc0358 surface X5c (REFDIR, see x5c_cover.py), compare Studio's map of the face (FACEMAP, read_studio.py on
render_face.py's stack of the face mesh, same canvas as the coarse mesh) with Studio's map along X5c itself (REFMAP, the
same read on X5c, which carries their letters), and optionally the map of the coarse mesh itself (ORIGMAP). Pearson r
raw and after a 9 px box blur on the peel's stride grid (letters are 100 to 300 px). MAPCMP_LIM keeps only points within
that many voxels of the coarse mesh.
usage: python mapcmp.py peel/ply3380b slabs/PHerc0358/ply3380b ply3380b__fpdown00 ref358 x5c_map.npy face_map.npy"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_tifxyz as rt  # noqa: E402

HALF, STRIDE = 48, 2
udir, mdir, face, G = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
REFMAP, FACEMAP = Path(sys.argv[5]), Path(sys.argv[6])
ORIGMAP = Path(sys.argv[7]) if len(sys.argv) > 7 else None
HALF = (json.loads((udir / 'facepeel.json').read_text())['thick_shape'][0] - 1) // 2   # the peel's own half
meta = json.loads((mdir / 'meta.json').read_text())
X, Y, Z = (tifffile.imread(str(mdir / f'{c}.tif')) for c in 'xyz')
sc = float(meta['scale'][0]), float(meta['scale'][1])
surf = rt.Surface(X, Y, Z, sc, normal_mode='nearest', px_shift=0.0)
H, W = surf.H, surf.W
r, c = np.arange(0, H, STRIDE), np.arange(0, W, STRIDE)
gy, gx = surf.grid_coords(0, H, 0, W)
P, ok = rt.bilerp(surf.P, surf.valid, gy[r], gx[c])
N, nok = surf.normals(gy[r], gx[c])
ok &= nok
XT = np.stack([tifffile.imread(str(G / f'X5c.tifxyz/{k}.tif')).astype(np.float64) for k in 'xyz'], -1)
xv = (XT[..., 0] != -1) & np.isfinite(XT).all(-1)
gn = np.full(XT.shape, np.nan)
cr = np.cross(XT[1:-1, 2:] - XT[1:-1, :-2], XT[2:, 1:-1] - XT[:-2, 1:-1])
nv = np.linalg.norm(cr, axis=-1)
gn[1:-1, 1:-1] = cr / np.maximum(nv, 1e-9)[..., None]
ok_x = xv & np.isfinite(gn).all(-1)
ii, jj = np.nonzero(ok_x)
xs, xn = XT[ok_x], gn[ok_x]
tree = cKDTree(xs)
h = np.load(udir / face / 'height.npy')
m = np.isfinite(h) & ok
q = P[m] + (h[m] - HALF)[:, None] * N[m]
d, k = tree.query(q, distance_upper_bound=4.0)
hit = np.isfinite(d)
t = np.full(len(q), np.inf)
t[hit] = np.abs(((q[hit] - xs[k[hit]]) * xn[k[hit]]).sum(-1))
on = t <= 2.0
LIM = float(os.environ['MAPCMP_LIM']) if os.environ.get('MAPCMP_LIM') else None
if LIM is not None:
    on &= np.abs(h[m] - HALF) <= LIM
ry, rx = np.nonzero(m)
ry, rx = ry[on], rx[on]
xi, xj = ii[k[on]] * 4, jj[k[on]] * 4          # X5c canvas pixel of the nearest node (scale 0.25)
ref = np.load(REFMAP).astype(np.float32)
xi, xj = np.clip(xi, 0, ref.shape[0] - 1), np.clip(xj, 0, ref.shape[1] - 1)
grid = np.zeros(ok.shape, bool)
grid[ry, rx] = True


def onstride(a):
    return a[::STRIDE, ::STRIDE][:ok.shape[0], :ok.shape[1]].astype(np.float32)


def blur_pair(a_vals, b_vals):
    A = np.zeros(ok.shape, np.float32)
    B = np.zeros(ok.shape, np.float32)
    A[ry, rx], B[ry, rx] = a_vals, b_vals
    w = uniform_filter(grid.astype(np.float32), 9)
    A, B = uniform_filter(A, 9) / np.maximum(w, 1e-6), uniform_filter(B, 9) / np.maximum(w, 1e-6)
    g = grid & (w > 0.5)
    return A[g], B[g]


refv = ref[xi, xj]
out = dict(face=face, points_on_x5c=int(on.sum()))
srcs = {'peel': FACEMAP, 'orig': ORIGMAP}
for name, mp in srcs.items():
    if mp is None:
        continue
    a = onstride(np.load(mp))[ry, rx]
    r0 = float(np.corrcoef(a, refv)[0, 1])
    A, B = blur_pair(a, refv)
    r9 = float(np.corrcoef(A, B)[0, 1])
    out[name] = dict(r=round(r0, 4), r_blur9=round(r9, 4), mean=round(float(a.mean()), 4))
out['x5c_mean'] = round(float(refv.mean()), 2)
from scipy.ndimage import gaussian_filter  # noqa: E402
dots = (N[m][on] * xn[k[on]]).sum(-1)
out['normal_dot_m7_x5c'] = dict(r=round(float(np.median(dots)), 4), r_blur9=round(float((dots < 0).mean()), 4), mean=round(float(dots.mean()), 4))
out['offset_from_coarse'] = dict(r=round(float(np.median(h[m][on] - HALF)), 3), r_blur9=None, mean=round(float((h[m][on] - HALF).mean()), 3))
hz = np.where(m, h, 0.0)
for sg in (4, 16):                     # stride px: high-pass height residual against the winners' ink map
    wv = gaussian_filter(m.astype(float), sg)
    res = h - gaussian_filter(hz, sg) / np.maximum(wv, 1e-6)
    out[f'height_resid_s{sg}'] = dict(r=round(float(np.corrcoef(res[ry, rx], refv)[0, 1]), 4),
                                      r_blur9=None, mean=round(float(np.abs(res[ry, rx]).mean()), 3))
print(json.dumps(out, indent=1))
Path(f'mapcmp_{udir.name}_{face}' + ('' if LIM is None else f'_lim{LIM:g}') + '.json').write_text(json.dumps(out, indent=1))
