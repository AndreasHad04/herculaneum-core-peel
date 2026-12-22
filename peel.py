#!/usr/bin/env python3
"""peel.py: face-exact surfaces around a coarse mesh, found from the CT alone, as the PHerc0358 winners
built theirs, but with no human seed: every seed comes from a coarse grid. Steps 2 and 3 port their crossings.py and
peel.py (github.com/l-pommeret/PHerc0358-first-letters, method/scripts/study2_peel, MIT License, Copyright (c) 2026 The
Greek Library Team, see LICENSE).

1. A thick slab along the coarse mesh (render_tifxyz.py, layer j samples p + (j - HALF) * n).
2. Every air to papyrus crossing in each pixel column (Gaussian sigma 1.5 in plane, the smoothed value rises through T after
   at least two voxels under TAIR), sub-voxel, in both directions: up (air at lower k) and down (air at higher k).
3. Their seeded front growth per direction: a pixel joins a face when one of its crossings lies within TOL of the mean of
   its grown neighbours, used crossings are removed, the next face grows from the next unused grid seed.
4. Each face with at least MINPX pixels (at the stride) is written as its stride-grid height map (--heights-only, the
   input of face2mesh.py), or as a 31-layer stack (layer j samples the face height plus (j - 15) voxels along +n).

usage: peel.py --mesh-dir DIR --volume URL --out DIR [--half 48] [--tol 2] [--stride 2] [--minpx 4000] [--maxsurf 40]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--mesh-dir', required=True)
ap.add_argument('--volume', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--renderer-dir', default=str(Path(__file__).resolve().parent))
ap.add_argument('--half', type=int, default=48)
ap.add_argument('--tol', type=float, default=2.0)
ap.add_argument('--stride', type=int, default=2)
ap.add_argument('--minpx', type=int, default=4000)
ap.add_argument('--maxsurf', type=int, default=40)
ap.add_argument('--grid', type=int, default=40)
ap.add_argument('--T', type=float, default=100.0)
ap.add_argument('--tair', type=float, default=92.0)
ap.add_argument('--threads', type=int, default=8)
ap.add_argument('--workers', type=int, default=3)
ap.add_argument('--cap-gb', type=float, default=4.0)
ap.add_argument('--heights-only', action='store_true', help='write each face as height.npy and face.json only (no 31-layer stack)')
ap.add_argument('--min-points', type=int, default=0, help='skip faces with fewer peel-stride points')
ap.add_argument('--save-thick', action='store_true', help='keep the 97-plane slab as thick.npy and valid_thick.npy')
ap.add_argument('--T-rel', type=float, default=None, help='set T and TAIR from this slab: air mode + rel x (papyrus mode - air mode)')
ap.add_argument('--tair-rel', type=float, default=None)
a = ap.parse_args()
me = Path(__file__).resolve()
print('peel sha256', hashlib.sha256(me.read_bytes()).hexdigest()[:16], 'pid', os.getpid(), time.strftime('%F %T'), flush=True)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, a.renderer_dir)
import render_tifxyz as rt  # noqa: E402
import tifffile  # noqa: E402

mesh = Path(a.mesh_dir)
meta = json.loads((mesh / 'meta.json').read_text())
X, Y, Z = (tifffile.imread(str(mesh / f'{c}.tif')) for c in 'xyz')
sc = meta['scale']
sc = (float(sc[0]), float(sc[1])) if isinstance(sc, (list, tuple)) else (float(sc), float(sc))
rt.NUM_LAYERS, rt.CENTER = 2 * a.half + 1, float(a.half)
rt.RESULTS, rt.LOG = out, out / 'thick_render.log'
surf = rt.Surface(X, Y, Z, sc, normal_mode='nearest', px_shift=0.0)
url = a.volume.rstrip('/')
shape, _ = rt.volume_shape(url)
t0 = time.time()
cache = rt.ChunkCache(url, shape, a.threads)
thick, valid, info, _ = rt.render_surface(surf, cache, 1.0, 0.0, a.workers, a.cap_gb * 1e9, mesh.name)
D, H, W = thick.shape
assert D == 2 * a.half + 1 and thick.dtype == np.uint8, thick.shape
print('thick', thick.shape, 'valid', int(valid.sum()), 'render s', round(time.time() - t0, 1), flush=True)
if a.save_thick:
    np.save(out / 'thick.npy', thick)
    np.save(out / 'valid_thick.npy', valid)
HIST = np.zeros(256, np.int64)                      # smoothed values on valid pixels, every 4th plane of the up pass


def modes(hc):
    """Otsu split of a 256-bin histogram, then the most common value on each side (air, papyrus)"""
    cs = np.cumsum(hc)
    tot = max(int(cs[-1]), 1)
    w0 = cs / tot
    mu = np.cumsum(hc * np.arange(256)) / tot
    ot = int(np.nanargmax((mu[-1] * w0 - mu) ** 2 / np.maximum(w0 * (1 - w0), 1e-12)))
    return ot, int(hc[:ot].argmax()), int(ot + hc[ot:].argmax()), w0


def gauss(a, sigma=1.5, truncate=4.0):
    """scipy.ndimage.gaussian_filter(a, sigma) in numpy: separable, mode reflect (numpy symmetric padding), radius
    int(truncate * sigma + 0.5), so the peel runs in the render venv"""
    r = int(truncate * sigma + 0.5)
    x = np.arange(-r, r + 1, dtype=np.float64)
    w = np.exp(-0.5 * (x / sigma) ** 2)
    w = (w / w.sum()).astype(np.float32)
    out = a.astype(np.float32)
    for ax in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[ax] = (r, r)
        b = np.pad(out, pad, mode='symmetric')
        n = out.shape[ax]
        acc = np.zeros_like(out)
        for i in range(2 * r + 1):
            acc += w[i] * (b[i:i + n] if ax == 0 else b[:, i:i + n])
        out = acc
    return out


def crossings(st, valid, hist=False):
    """their crossings.py on a (D, H, W) stack: k where the smoothed value first reaches T after nair planes under TAIR"""
    nair = 2
    buf, Ys, Xs, Ss = {}, [], [], []
    for k in range(st.shape[0]):
        buf[k] = gauss(st[k])
        if hist and k % 4 == 0:
            HIST[:] += np.bincount(np.clip(buf[k][valid], 0, 255).astype(np.int64), minlength=256)
        if k >= nair + 1:
            p, q = buf[k - 1], buf[k]
            c = (p < a.T) & (q >= a.T) & valid
            for j in range(1, nair + 1):
                c &= buf[k - j] < a.tair
            yy, xx = np.nonzero(c)
            frac = np.clip((a.T - p[yy, xx]) / np.maximum(q[yy, xx] - p[yy, xx], 1e-3), 0, 1)
            Ys.append(yy)
            Xs.append(xx)
            Ss.append((k - 1) + frac)
        buf.pop(k - nair - 1, None)
    return np.concatenate(Ys), np.concatenate(Xs), np.concatenate(Ss).astype(np.float32)


def peel(y, x, k):
    """their peel.py: seeded height-continuous front growth, every seed from the coarse grid"""
    s = a.stride
    m = (y % s == 0) & (x % s == 0)
    y, x, k = y[m] // s, x[m] // s, k[m]
    Hh, Wh = (H + s - 1) // s, (W + s - 1) // s
    pix = y * Wh + x
    order = np.lexsort((k, pix))
    pix, k = pix[order], k[order]
    first = np.r_[True, pix[1:] != pix[:-1]]
    start = np.nonzero(first)[0]
    rank = np.arange(len(pix)) - np.repeat(start, np.diff(np.r_[start, len(pix)]))
    K = int(rank.max()) + 1
    C = np.full((Hh * Wh, K), np.nan, np.float32)
    C[pix, rank] = k
    NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def grow(p0, k0):
        Hm = np.full(Hh * Wh, np.nan, np.float32)
        slot = np.full(Hh * Wh, -1, np.int16)
        j = int(np.nanargmin(np.abs(C[p0] - k0)))
        Hm[p0], slot[p0] = C[p0, j], j
        front, n = np.array([p0]), 1
        while len(front):
            fy, fx = np.divmod(front, Wh)
            cand = []
            for dy, dx in NB:
                yy, xx = fy + dy, fx + dx
                ok = (yy >= 0) & (yy < Hh) & (xx >= 0) & (xx < Wh)
                cand.append(yy[ok] * Wh + xx[ok])
            cand = np.unique(np.concatenate(cand))
            cand = cand[np.isnan(Hm[cand])]
            if not len(cand):
                break
            cy, cx = np.divmod(cand, Wh)
            acc, cnt = np.zeros(len(cand), np.float32), np.zeros(len(cand), np.float32)
            for dy, dx in NB:
                yy, xx = cy + dy, cx + dx
                ok = (yy >= 0) & (yy < Hh) & (xx >= 0) & (xx < Wh)
                v = np.full(len(cand), np.nan, np.float32)
                v[ok] = Hm[yy[ok] * Wh + xx[ok]]
                f = np.isfinite(v)
                acc[f] += v[f]
                cnt[f] += 1
            pred = acc / np.maximum(cnt, 1)
            d = np.abs(C[cand] - pred[:, None])
            d[np.isnan(d)] = 1e9
            j = d.argmin(1)
            ok = d[np.arange(len(cand)), j] <= a.tol
            new = cand[ok]
            Hm[new], slot[new] = C[new, j[ok]], j[ok]
            front, n = new, n + len(new)
        return Hm, slot, n

    faces = []
    gy, gx = np.meshgrid(np.arange(a.grid // 2, Hh, a.grid), np.arange(a.grid // 2, Wh, a.grid), indexing='ij')
    for p in (gy * Wh + gx).ravel():
        while np.isfinite(C[p]).any() and len(faces) < a.maxsurf:
            Hm, slot, n = grow(p, C[p][np.isfinite(C[p])][0])
            f = slot >= 0
            C[np.nonzero(f)[0], slot[f]] = np.nan
            if n >= a.minpx:
                faces.append((n, Hm.reshape(Hh, Wh)))
    faces.sort(key=lambda t: -t[0])
    return faces


def face_unit(h_s, direction, i):
    """31-layer stack around one face, layer j at height + (j - 15) along +n, written as a screen unit"""
    s = a.stride
    hf = np.repeat(np.repeat(h_s, s, 0), s, 1)[:H, :W]
    ok = np.isfinite(hf) & valid
    st = np.zeros((31, H, W), np.uint8)
    yy, xx = np.nonzero(ok)
    base = hf[yy, xx]
    for j in range(31):
        kk = base + (j - 15)
        k0 = np.clip(np.floor(kk).astype(np.int64), 0, D - 1)
        k1 = np.clip(k0 + 1, 0, D - 1)
        w = np.clip(kk - k0, 0, 1)
        v = (1 - w) * thick[k0, yy, xx] + w * thick[k1, yy, xx]
        st[j, yy, xx] = np.clip(v + 0.5, 0, 255).astype(np.uint8)
    name = f'{mesh.name}__fp{direction}{i:02d}'
    u = out / name
    u.mkdir(exist_ok=True)
    np.save(u / 'stack.npy', st)
    np.save(u / 'valid.npy', ok)
    rec = dict(label=name, mesh_dir=mesh.name, direction=direction, face=i, px=int(ok.sum()), mean_k=round(float(np.nanmean(h_s)), 2),
               half=a.half, tol=a.tol, stride=a.stride, T=a.T, tair=a.tair, canvas=[H, W], volume=url,
               convention='layer j samples the face height plus (j - 15) along +n of the coarse mesh',
               stack_sha256=hashlib.sha256(st.tobytes()).hexdigest(), script_sha256=hashlib.sha256(me.read_bytes()).hexdigest())
    (u / 'render.json').write_text(json.dumps(rec, indent=1))
    np.save(u / 'height.npy', h_s.astype(np.float32))
    (u / 'DONE').write_text(rec['stack_sha256'] + '\n')
    return rec


def face_height(h_s, direction, i, n):
    """the face as its stride-grid height map only, for face2mesh.py"""
    name = f'{mesh.name}__fp{direction}{i:02d}'
    u = out / name
    u.mkdir(exist_ok=True)
    np.save(u / 'height.npy', h_s.astype(np.float32))
    rec = dict(label=name, mesh_dir=mesh.name, direction=direction, face=i, points=int(n), mean_k=round(float(np.nanmean(h_s)), 2),
               half=a.half, tol=a.tol, stride=a.stride, T=a.T, tair=a.tair, canvas=[H, W], volume=url,
               script_sha256=hashlib.sha256(me.read_bytes()).hexdigest())
    (u / 'face.json').write_text(json.dumps(rec, indent=1))
    return rec


summary = []
if a.T_rel is not None:                             # per-volume thresholds from this slab's own air and papyrus modes
    PRE = np.zeros(256, np.int64)
    for k in range(0, D, 4):
        PRE += np.bincount(np.clip(gauss(thick[k])[valid], 0, 255).astype(np.int64), minlength=256)
    _, lo0, hi0, _ = modes(PRE)
    a.T = lo0 + a.T_rel * (hi0 - lo0)
    a.tair = lo0 + (a.tair_rel if a.tair_rel is not None else a.T_rel * 0.92) * (hi0 - lo0)
    print('auto thresholds: air', lo0, 'papyrus', hi0, 'T', round(a.T, 2), 'TAIR', round(a.tair, 2), flush=True)
for direction in ('up', 'down'):
    st = thick if direction == 'up' else thick[::-1]
    y, x, k = crossings(st, valid, hist=direction == 'up')
    if direction == 'down':
        k = (D - 1) - k                                   # back to the coarse mesh's k
    faces = peel(y.astype(np.int64), x.astype(np.int64), k)
    print(direction, 'crossings', len(k), 'faces', len(faces), 'px', [n for n, _ in faces[:10]], flush=True)
    for i, (n, h_s) in enumerate(faces):
        if n < a.min_points:
            continue
        rec = face_height(h_s, direction, i, n) if a.heights_only else face_unit(h_s, direction, i)
        summary.append(rec)
        print('unit', rec['label'], 'px', rec.get('px', rec.get('points')), 'mean k', rec['mean_k'], flush=True)
otsu, lo, hi, w0 = modes(HIST)
hist = dict(otsu=otsu, air_mode=int(lo), papyrus_mode=int(hi), p05=int(np.searchsorted(w0, 0.05)), p50=int(np.searchsorted(w0, 0.5)),
            p95=int(np.searchsorted(w0, 0.95)), T=a.T, tair=a.tair, T_rel=round(float((a.T - lo) / max(hi - lo, 1)), 4),
            tair_rel=round(float((a.tair - lo) / max(hi - lo, 1)), 4))
print('slab histogram', hist, flush=True)
(out / 'facepeel.json').write_text(json.dumps(dict(mesh=mesh.name, volume=url, thick_shape=[D, H, W], render_info=info, units=summary,
                                                     hist=hist, hist_counts=HIST.tolist()), indent=1))
print('done', len(summary), 'units', time.strftime('%F %T'), flush=True)
