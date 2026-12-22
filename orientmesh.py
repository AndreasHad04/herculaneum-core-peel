#!/usr/bin/env python3
"""orientmesh.py OUT NAME CX CY CZ NX NY NZ HALF TEMPLATE_META [STEP]: an oriented flat coarse mesh for the face peel.
The plane through (CX, CY, CZ) voxels with normal (NX, NY, NZ), a square of HALF voxels each side, nodes every STEP
voxels (default 8, tifxyz scale 1 / STEP). In-plane axes: u = normalised (n x e) for the world axis e least aligned
with n, v = n x u, rows along v and columns along u, so the renderer's normal (column step x row step) points along +n
or -n (the peel reads both directions). TEMPLATE_META gives sample, scan and voxel_um (any meta.json of the scan).
usage: python orientmesh.py slabs oz18378p000 4042.0 5945.1 18428.0 0.32741 -0.75016 -0.57447 600 template/meta.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import tifffile


def build(out, name, c, n, half, tmpl, step=8.0):
    c = np.array([float(v) for v in c])
    n = np.array([float(v) for v in n])
    n /= np.linalg.norm(n)
    half = float(half)
    e = np.eye(3)[int(np.argmin(np.abs(n)))]
    u = np.cross(n, e)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    s = np.arange(-half, half + 1e-6, step)
    B, A = np.meshgrid(s, s, indexing='ij')                   # rows along v, columns along u
    P = c[None, None, :] + A[..., None] * u[None, None, :] + B[..., None] * v[None, None, :]
    assert np.allclose((P - c) @ n, 0.0, atol=1e-3)
    o = Path(out) / name
    o.mkdir(parents=True, exist_ok=False)
    for k, ch in enumerate('xyz'):
        tifffile.imwrite(o / f'{ch}.tif', P[..., k].astype(np.float32))
    meta = {k: tmpl[k] for k in ('sample', 'scan', 'voxel_um') if k in tmpl}
    meta.update(format='tifxyz', type='seg', uuid=name, scale=[1 / step, 1 / step],
                plane=dict(centre=c.round(1).tolist(), normal=n.round(4).tolist(), u=u.round(4).tolist(),
                           v=v.round(4).tolist(), half=half), width_mm=round(2 * half * float(tmpl['voxel_um']) / 1e3, 3))
    (o / 'meta.json').write_text(json.dumps(meta, indent=1))
    return A.shape, n


def main():
    out, name = sys.argv[1], sys.argv[2]
    tmpl = json.loads(Path(sys.argv[10]).read_text())
    step = float(sys.argv[11]) if len(sys.argv) > 11 else 8.0
    shp, n = build(out, name, sys.argv[3:6], sys.argv[6:9], sys.argv[9], tmpl, step)
    print(name, 'grid', shp, 'canvas px', shp[0] * 8, 'normal', n.round(3).tolist())


if __name__ == '__main__':
    main()
