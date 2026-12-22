#!/usr/bin/env python3
"""render_face.py MESHDIR VOLUME_URL OUT.npy [THREADS]: 31 planes along a tifxyz surface for Studio's read, plane 15 on
the surface and layer j at p + (j - 15) n (nearest-vertex normals, sign +1, no pixel shift), Studio's own render recipe.
Writes OUT.npy (uint8, 31 x H x W) and OUT_valid.npy (bool, H x W). RENDER_VCD3D=1 reads the bucket's lossless vc-delta3d
copy of the volume (pip install vc-delta3d), same voxels, fewer bytes.
usage: python render_face.py faces/PHerc0358__fmply3380bdown00 https://.../volumes/VOLUME.zarr/0 stack.npy 16
"""
import json
import sys
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_tifxyz as rt  # noqa: E402


def main():
    mesh, url, out = Path(sys.argv[1]), sys.argv[2].rstrip('/'), Path(sys.argv[3])
    threads = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    meta = json.loads((mesh / 'meta.json').read_text())
    X, Y, Z = (tifffile.imread(str(mesh / f'{c}.tif')) for c in 'xyz')
    sc = meta['scale']
    sc = (float(sc[0]), float(sc[1])) if isinstance(sc, (list, tuple)) else (float(sc), float(sc))
    surf = rt.Surface(X, Y, Z, sc, normal_mode='nearest', px_shift=0.0)
    shape, _ = rt.volume_shape(url)
    cache = rt.ChunkCache(url, shape, threads)
    stack, valid, info, _ = rt.render_surface(surf, cache, 1.0, 0.0, 2, 8e9, mesh.name)
    assert stack.dtype == np.uint8 and stack.shape == (rt.NUM_LAYERS,) + valid.shape
    np.save(out, stack)
    np.save(out.with_name(out.stem + '_valid.npy'), valid)
    print(mesh.name, 'canvas', valid.shape, 'valid px', int(valid.sum()), flush=True)


if __name__ == '__main__':
    main()
