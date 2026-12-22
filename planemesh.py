"""planemesh.py OUT AXIS LEVEL A0 A1 B0 B1 TEMPLATE_META [NAME]: a flat coarse mesh for the face
peel where no segmentation exists (crumpled cores): the plane AXIS = LEVEL (voxels, axis x, y or z), spanning the other
two axes over [A0, A1) and [B0, B1) in voxel coordinates, as tifxyz at scale 0.125 (a node every 8 voxels). The order of
the in-plane axes follows our segment meshes (rows run along the second axis, columns along the first, so a y plane has rows
along z and columns along x). meta.json copies the scroll's fields (sample, scan, voxel_um) from TEMPLATE_META.
Three plane families (x, y, z) hold every sheet within about 55 degrees of one family's normal, inside the peel's
height-continuity slope.
usage: python planemesh.py slabs/PHerc0358 y 3380 1900 3600 9000 10800 template/meta.json ply3380b"""
import json
import sys
from pathlib import Path

import numpy as np
import tifffile

out, axis, level = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3])
a0, a1, b0, b1 = map(float, sys.argv[4:8])
tmpl = json.loads(Path(sys.argv[8]).read_text())
other = {'x': ('y', 'z'), 'y': ('x', 'z'), 'z': ('x', 'y')}[axis]
STEP = 8.0
ca = np.arange(a0, a1, STEP)
rb = np.arange(b0, b1, STEP)
B, A = np.meshgrid(rb, ca, indexing='ij')
coords = {axis: np.full(A.shape, level), other[0]: A, other[1]: B}
name = sys.argv[9] if len(sys.argv) > 9 else f"pl{axis}{int(level)}_{int(a0)}_{int(b0)}"
o = out / name
o.mkdir(parents=True, exist_ok=False)
for c in 'xyz':
    tifffile.imwrite(o / f'{c}.tif', coords[c].astype(np.float32))
meta = {k: tmpl[k] for k in ('sample', 'scan', 'voxel_um') if k in tmpl}
meta.update(format='tifxyz', type='seg', uuid=name, scale=[1 / STEP, 1 / STEP], plane=dict(axis=axis, level=level,
            span=[[other[0], a0, a1], [other[1], b0, b1]]), width_mm=round((a1 - a0) * float(tmpl['voxel_um']) / 1e3, 3),
            height_mm=round((b1 - b0) * float(tmpl['voxel_um']) / 1e3, 3))
(o / 'meta.json').write_text(json.dumps(meta, indent=1))
print(name, 'grid', A.shape, 'canvas px', A.shape[0] * 8, 'x', A.shape[1] * 8, 'mm', meta['width_mm'], 'x', meta['height_mm'])
