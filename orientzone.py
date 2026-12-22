#!/usr/bin/env python3
"""orientzone.py UMBILICUS_JSON VOLUME_ROOT TEMPLATE_META ZC OUTDIR [STEP] [HALF]: oriented flat slabs over a crumpled
core zone. Grid points every STEP voxels (default 500) through the box around the scroll's core axis at slice ZC (1200
voxels either side in x and y, 700 in z, the axis interpolated from the umbilicus control points), at each point the
local sheet normal from the CT alone (structure tensor of zarr level 2, Gaussian derivatives sigma 1, tensor averaged
over a Gaussian of 256 level-0 voxels), and a flat slab through the point along that normal (orientmesh.py, HALF
voxels either side, default 600). Points whose level-2 block is mostly air (mean under half the zone median) are
skipped. Axis-aligned slabs recover only a small share of an oblique sheet, slabs along the CT normal follow it.
Writes OUTDIR/slabs/oz<ZC>p<i> meshes, OUTDIR/oz<ZC>_points.json and OUTDIR/oz<ZC>_slabs.tsv, centre points first.
VOLUME_ROOT is the zarr root (level 2 is read from it), uncompressed uint8 chunks as the open data bucket serves them.
UMBILICUS_JSON holds control_points with x, y, z in level-0 voxels.
usage: python orientzone.py PHerc0800_umbilicus.json https://.../PHerc0800/volumes/SCAN.zarr template/meta.json 18378 zone
"""
import json
import sys
from pathlib import Path

import numpy as np
import urllib3
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import orientmesh  # noqa: E402

HXY, HZ, L, R = 1200, 700, 2, 256.0


def main():
    umb, url, tmpl_p, zc, outdir = sys.argv[1], sys.argv[2].rstrip('/'), sys.argv[3], int(sys.argv[4]), Path(sys.argv[5])
    step = int(sys.argv[6]) if len(sys.argv) > 6 else 500
    half = int(sys.argv[7]) if len(sys.argv) > 7 else 600
    tmpl = json.loads(Path(tmpl_p).read_text())
    http = urllib3.PoolManager(maxsize=16, timeout=urllib3.Timeout(connect=20, read=180), retries=3)
    za = json.loads(http.request('GET', f'{url}/{L}/.zarray').data)
    shape, ch = za['shape'], za['chunks']
    assert za['dtype'] == '|u1' and za.get('compressor') is None, za
    cache = {}

    def chunk(k):
        if k not in cache:
            r = http.request('GET', f'{url}/{L}/{k[0]}/{k[1]}/{k[2]}')
            cache[k] = np.frombuffer(r.data, np.uint8).reshape(ch) if r.status == 200 else np.zeros(ch, np.uint8)
        return cache[k]

    def block(c, h):
        # level-L voxels around level-0 point c (x, y, z), h level-L voxels each side, as a z, y, x array
        cz, cy, cx = (int(round(c[2] / 2 ** L)), int(round(c[1] / 2 ** L)), int(round(c[0] / 2 ** L)))
        lo = [cz - h, cy - h, cx - h]
        out = np.zeros((2 * h + 1,) * 3, np.float32)
        for kz in range(max(0, lo[0]) // ch[0], min(shape[0] - 1, lo[0] + 2 * h) // ch[0] + 1):
            for ky in range(max(0, lo[1]) // ch[1], min(shape[1] - 1, lo[1] + 2 * h) // ch[1] + 1):
                for kx in range(max(0, lo[2]) // ch[2], min(shape[2] - 1, lo[2] + 2 * h) // ch[2] + 1):
                    a = chunk((kz, ky, kx))
                    g0 = [kz * ch[0], ky * ch[1], kx * ch[2]]
                    s_src, s_dst = [], []
                    for i in range(3):
                        a0, a1 = max(lo[i], g0[i]), min(lo[i] + 2 * h + 1, g0[i] + ch[i])
                        if a1 <= a0:
                            break
                        s_src.append(slice(a0 - g0[i], a1 - g0[i]))
                        s_dst.append(slice(a0 - lo[i], a1 - lo[i]))
                    else:
                        out[tuple(s_dst)] = a[tuple(s_src)]
        return out

    def normal(c):
        h = int(np.ceil(1.5 * R / 2 ** L))
        b = block(c, h)
        g = [ndi.gaussian_filter(b, 1.0, order=o) for o in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
        w = np.exp(-0.5 * (np.linalg.norm(np.indices(b.shape) - h, axis=0) / (R / 2 ** L / 2)) ** 2)
        J = np.array([[(w * g[i] * g[j]).sum() for j in range(3)] for i in range(3)])
        ev, evec = np.linalg.eigh(J)
        return evec[:, 2][::-1], float((ev[2] - ev[1]) / max(ev[2] + ev[1], 1e-12)), float((w * b).sum() / w.sum())

    cp = json.loads(Path(umb).read_text())['control_points']
    a = np.array(sorted([[q['z'], q['y'], q['x']] for q in cp]), float)
    yc, xc = float(np.interp(zc, a[:, 0], a[:, 1])), float(np.interp(zc, a[:, 0], a[:, 2]))
    zs = np.arange(zc - HZ + step // 2, zc + HZ, step)
    ys = np.arange(yc - HXY + step // 2, yc + HXY, step)
    xs = np.arange(xc - HXY + step // 2, xc + HXY, step)
    pts = [np.array([x, y, z]) for z in zs for y in ys for x in xs]
    pts.sort(key=lambda p: (p[0] - xc) ** 2 + (p[1] - yc) ** 2 + (p[2] - zc) ** 2)
    res = [(p,) + normal(p) for p in pts]
    med = float(np.median([r[3] for r in res]))
    rows, kept = [], []
    for i, (p, n, coh, mean) in enumerate(res):
        if mean < 0.5 * med:
            continue
        name = f'oz{zc}p{i:03d}'
        if not (outdir / 'slabs' / name).exists():
            orientmesh.build(outdir / 'slabs', name, [round(v, 1) for v in p], [round(float(v), 5) for v in n], half, tmpl)
        rows.append('\t'.join([name] + [str(round(float(v), 1)) for v in p] + [str(round(float(v), 5)) for v in n]
                              + [str(round(coh, 3)), str(round(mean, 1))]))
        kept.append(dict(name=name, xyz=[round(float(v), 1) for v in p], normal=[round(float(v), 4) for v in n],
                         coherence=round(coh, 3), mean=round(mean, 1)))
    (outdir / f'oz{zc}_slabs.tsv').write_text('name\tx\ty\tz\tnx\tny\tnz\tcoherence\tmean\n' + '\n'.join(rows) + '\n')
    (outdir / f'oz{zc}_points.json').write_text(json.dumps(dict(axis_yx=[yc, xc], step=step, half=half,
                                                                median_mean=med, kept=kept), indent=1))
    print('zone z', zc, 'points', len(pts), 'kept', len(rows), 'median level-2 mean', round(med, 1), flush=True)


if __name__ == '__main__':
    main()
