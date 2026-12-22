"""face2mesh.py UNITDIR MESHDIR OUTROOT FACE [FACE ...]: a peeled face becomes a tifxyz mesh for the render and the
Studio read (render_face.py, read_studio.py), so the read samples along
the face's own geometry with real CT everywhere, instead of 40 vx off the coarse mesh along its per-vertex normals with
zeroed gaps.
Face points are rebuilt as peel.py sampled them (render_tifxyz.Surface, nearest normals, layer k at p + (k - 48) n, peel
stride 2). The offset d = h - 48 is extended over the whole coarse piece by normalised Gaussian averages of the face's own
offsets (smallest sigma with support wins), positions q = p + d n are smoothed by a normalised Gaussian of sigma 1.5 grid
nodes (removes the parameterisation steps the per-vertex normals leave), and the grid is written at scale 0.5 (2 canvas
px a node, the canvas equals the coarse piece's), keeping nodes within 256 nodes (one 512 px read window) of the face.
face.npy marks the grid nodes that lie on the peeled face.
usage: python face2mesh.py peel/ply3380b slabs/PHerc0358/ply3380b faces auto
(FACE names a face folder of the peel output, auto takes the largest ones: MINPTS and MAXFACES in the environment)"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import distance_transform_edt, gaussian_filter

sys.path.insert(0, os.environ.get('RENDERER_DIR', str(Path(__file__).resolve().parent)))
import render_tifxyz as rt  # noqa: E402

HALF, STRIDE, REACH = 48, 2, 256
udir, mdir, oroot = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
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
assert ok.shape == (-(-H // STRIDE), -(-W // STRIDE)), (ok.shape, H, W)     # the face mesh canvas is 2 x this grid


def nfill(val, have, target, sigmas=(1, 2, 4, 8, 16, 32, 64, 128, 256)):
    """every target node takes the normalised Gaussian mean of the known values at the smallest sigma with support"""
    out = np.where(have, val, np.nan)
    z = np.where(have, val, 0.0)
    w0 = have.astype(np.float64)
    for s in sigmas:
        need = target & ~np.isfinite(out)
        if not need.any():
            break
        w = gaussian_filter(w0, s)
        g = gaussian_filter(z, s) / np.maximum(w, 1e-12)
        put = need & (w > 1e-3)
        out[put] = g[put]
    return out


SCROLL = os.environ.get('SCROLL', 'PHerc0358')
faces = sys.argv[4:]
if faces == ['auto']:                              # the largest faces of each direction, MINPTS peel-stride points or more
    MINPTS, MAXF = int(os.environ.get('MINPTS', '50000')), int(os.environ.get('MAXFACES', '4'))
    js = [json.loads((u / 'face.json').read_text()) for u in udir.iterdir() if (u / 'face.json').exists()]
    faces = []
    for dr in ('up', 'down'):
        faces += [j['label'] for j in sorted((j for j in js if j['direction'] == dr and j['points'] >= MINPTS), key=lambda j: -j['points'])[:MAXF]]
rows = []
for face in faces:
    h = np.load(udir / face / 'height.npy').astype(np.float64)
    assert h.shape == ok.shape, (h.shape, ok.shape)
    f = np.isfinite(h) & ok
    tg = ok & (distance_transform_edt(~f) <= REACH)     # one 512 px Studio window around the face
    hf = int(json.loads((udir / face / 'face.json').read_text()).get('half', HALF))   # the peel's own half (peel.py --half)
    d = nfill(h - hf, f, tg)
    assert np.isfinite(d[tg]).all(), 'fill left holes'
    q = P + np.where(tg, d, 0.0)[..., None] * N
    q = np.where(tg[..., None], q, 0.0)
    wm = gaussian_filter(tg.astype(np.float64), 1.5)
    qs = np.stack([gaussian_filter(q[..., k], 1.5) for k in range(3)], -1) / np.maximum(wm, 1e-12)[..., None]
    qs[~tg] = -1.0
    move = np.linalg.norm(qs[f] - q[f], axis=-1)
    name = f"{SCROLL}__fm{face.split('__')[0].split('_')[-1]}{face.split('__fp')[-1]}"
    o = oroot / name
    o.mkdir(parents=True, exist_ok=True)
    for k, ch in enumerate('xyz'):
        tifffile.imwrite(o / f'{ch}.tif', qs[..., k].astype(np.float32))
    np.save(o / 'face.npy', f)
    m2 = dict(meta)
    m2.update(uuid=name, scale=[0.5, 0.5], stride=2.0, source_face=face, source_mesh=mdir.name,
              face_nodes=int(f.sum()), piece_nodes=int(ok.sum()), mesh_nodes=int(tg.sum()), reach_nodes=REACH,
              rule='face offsets extended by normalised Gaussian means, positions smoothed sigma 1.5 nodes',
              smooth_move_vx_median=round(float(np.median(move)), 3), smooth_move_vx_p99=round(float(np.percentile(move, 99)), 3))
    for k in ('area_mm2', 'cells', 'nodes', 'bbox'):
        m2.pop(k, None)
    (o / 'meta.json').write_text(json.dumps(m2, indent=1))
    print(name, 'grid', qs.shape[:2], 'face nodes', int(f.sum()), 'of', int(ok.sum()),
          'smoothing move median', m2['smooth_move_vx_median'], 'p99', m2['smooth_move_vx_p99'], flush=True)
    um = float(meta.get('voxel_um', 9.362))
    vol = json.loads((udir / 'facepeel.json').read_text()).get('volume', '')
    rows.append([name, f'{int(f.sum()) * 4 * (um * 1e-4) ** 2:.3f}', f'{int(tg.sum()) * 4 * (um * 1e-4) ** 2:.3f}',
                 str(2 * ok.shape[0]), str(2 * ok.shape[1]), vol])
hdr = 'mesh face_cm2 mesh_cm2 canvas_h canvas_w volume_url'.split()
(oroot / 'faces.tsv').write_text('\n'.join('\t'.join(r) for r in [hdr] + rows) + '\n')
print('wrote', oroot / 'faces.tsv', len(rows), 'meshes', flush=True)
