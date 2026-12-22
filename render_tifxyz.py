#!/usr/bin/env python3
"""Sample a CT volume along a tifxyz surface: the conventions of villa's vc_render_tifxyz, in numpy on the CPU.

* canvas = lround(grid_shape / scale), output pixel (r, c) samples the stored grid at
  gx = sx * (c - (W - 1) / 2) + Ws / 2 (same for rows), positions are bilinear over the 4 surrounding stored vertices,
  all of which must be valid (a vertex is invalid when its x is -1 or any coordinate is not finite)
* normal = normalise(cross(P[r, c+1] - P[r, c-1], P[r+1, c] - P[r-1, c])), xyz order, taken at the nearest stored
  vertex ("nearest", VC's linear-mode default) or at the continuous grid position ("bilinear")
* layer k samples p + (k - 15 + layer_shift) * sign * n, trilinear in zyx with voxel centres on integers, 0 outside
  the volume, uint8 = truncation of the clamped float value

Volume chunks are fetched anonymously over HTTPS from the open data bucket into an in-memory cache.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import tifffile
import urllib3

BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com"
LOG = Path(os.environ.get("RENDER_LOG", "render.log"))
NUM_LAYERS = 31
CENTER = 0.5 * (NUM_LAYERS - 1)  # vc_render_tifxyz buildOffsetList: 15.0
CHUNK = 128
CHUNK_BYTES = CHUNK ** 3  # 2,097,152: uint8, compressor null, so every stored chunk is full size
# RENDER_VCD3D=1 reads the same voxels from the bucket's vc-delta3d copy of each volume (zarr v3, 1024^3 shards of
# 64^3 blocks, lossless, fewer bytes). Each 128^3 chunk is assembled from its 8 blocks, an absent block is 0.
VCD3D = os.environ.get("RENDER_VCD3D", "") == "1"
# RENDER_BLOCK64=1 (with RENDER_VCD3D=1) fetches only the 64^3 blocks that hold a trilinear corner of an in-bounds
# sample, the others stay 0 and are never read, so the output is unchanged.
BLOCK64 = os.environ.get("RENDER_BLOCK64", "") == "1"
VCD_SUFFIX = "-fast-q1-c64-v0.3.2.vcd3d.zarr"
SHARD, INNER = 1024, 64
NI = SHARD // INNER
ABSENT = 2 ** 64 - 1
KB = 1 << 10  # chunk-index radix for int64 keys, every volume here has < 1024 chunks per axis
TILE = 256
CENTRAL = int(CENTER)
HTTP = urllib3.PoolManager(num_pools=8, maxsize=64, retries=False,
                           timeout=urllib3.Timeout(connect=20, read=180))
_log_lock = threading.Lock()


def log(msg: str) -> None:
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg
    with _log_lock:
        print(line, flush=True)
        with open(LOG, "a") as f:
            f.write(line + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- HTTP

def http_get(url: str, expect_len: int | None = None, attempts: int = 10, headers: dict | None = None):
    """GET with retries. Returns (200, body) or (404, b""). Anything else is retried, then raised."""
    err = None
    for attempt in range(attempts):
        try:
            r = HTTP.request("GET", url, preload_content=True, headers=headers)
            if r.status == 404:
                return 404, b""
            if r.status == 200 or (headers and r.status == 206):
                if expect_len is None or len(r.data) == expect_len:
                    return 200, r.data
                err = f"body {len(r.data)} bytes, expected {expect_len}"
            else:
                err = f"HTTP {r.status}"
        except Exception as e:  # connection reset, timeout, DNS, ...
            err = repr(e)
        time.sleep(min(60.0, 0.5 * 2 ** attempt))
    raise RuntimeError(f"GET {url} failed after {attempts} attempts: {err}")


def s3_list(prefix: str):
    import re
    import urllib.parse
    prefixes, keys, token = [], [], None
    while True:
        q = {"list-type": "2", "prefix": prefix, "delimiter": "/"}
        if token:
            q["continuation-token"] = token
        st, body = http_get(BUCKET + "/?" + urllib.parse.urlencode(q))
        if st != 200:
            raise RuntimeError(f"list {prefix}: {st}")
        t = body.decode()
        prefixes += re.findall(r"<CommonPrefixes><Prefix>([^<]*)</Prefix></CommonPrefixes>", t)
        for c in re.findall(r"<Contents>(.*?)</Contents>", t, re.S):
            keys.append(re.search(r"<Key>([^<]*)</Key>", c).group(1))
        m = re.search(r"<NextContinuationToken>([^<]*)</NextContinuationToken>", t)
        if not m:
            return prefixes, keys
        token = m.group(1)


def fetch_small(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    st, body = http_get(url)
    if st != 200:
        raise RuntimeError(f"{url}: HTTP {st}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".partial")
    tmp.write_bytes(body)
    os.replace(tmp, dst)
    return dst


# ----------------------------------------------------------------------------- volume

def key_of(cz, cy, cx):
    return (np.asarray(cz, np.int64) * KB + np.asarray(cy, np.int64)) * KB + np.asarray(cx, np.int64)


def unkey(k: int):
    k = int(k)
    return k // (KB * KB), (k // KB) % KB, k % KB


class ChunkCache:
    """Per-segment in-memory chunk store. None marks an absent (404, all-zero) chunk."""

    def __init__(self, volume_url: str, shape, threads: int):
        self.url = volume_url
        self.shape = tuple(int(s) for s in shape)
        self.threads = threads
        self.data: dict[int, np.ndarray | None] = {}
        self.n200 = self.n404 = self.bytes = self.refetch = 0
        self.ever: set[int] = set()
        self.fetch_seconds = 0.0
        self.vcd = None
        if VCD3D:
            import vc_delta3d
            self.vcdec = vc_delta3d.decompress
            assert volume_url.endswith(".zarr/0"), volume_url
            self.vcd = volume_url[: -len(".zarr/0")] + VCD_SUFFIX + "/0"
            st, body = http_get(self.vcd + "/zarr.json")
            zj = json.loads(body)
            cfg = zj["codecs"][0]["configuration"]
            assert tuple(zj["shape"]) == self.shape and zj["data_type"] == "uint8", (zj["shape"], self.shape)
            assert zj["chunk_grid"]["configuration"]["chunk_shape"] == [SHARD] * 3, zj["chunk_grid"]
            assert cfg["chunk_shape"] == [INNER] * 3 and cfg.get("index_location", "end") == "end", cfg
            assert [c["name"] for c in cfg["codecs"]] == ["bytes", "vc-delta3d"], cfg["codecs"]
            assert cfg["codecs"][1].get("configuration", {}).get("quant") == 1, cfg["codecs"]   # quant 1 is the lossless setting
            assert zj.get("fill_value", 0) == 0, zj.get("fill_value")
            self.index = {}
            self.ilock = threading.Lock()
            self.n_blocks = self.n_absent = 0
        self.masks = None
        self.n_skipped = 0

    def _shard_index(self, s):
        with self.ilock:
            if s in self.index:
                return self.index[s]
        n = NI ** 3 * 16 + 4
        st, body = http_get(f"{self.vcd}/c/{s[0]}/{s[1]}/{s[2]}", expect_len=n, headers={"Range": f"bytes=-{n}"})
        idx = None if st == 404 else np.frombuffer(body[: NI ** 3 * 16], "<u8").reshape(NI, NI, NI, 2).copy()
        with self.ilock:
            self.index[s] = idx
        return idx

    def _one_vcd(self, k: int, cz, cy, cx):
        mask = self.masks.get(k, 255) if BLOCK64 and self.masks is not None else 255
        z0, y0, x0 = cz * CHUNK, cy * CHUNK, cx * CHUNK
        s = (z0 // SHARD, y0 // SHARD, x0 // SHARD)
        idx = self._shard_index(s)
        if idx is None:
            return k, None, 0
        blocks = []
        for dz in range(0, CHUNK, INNER):
            for dy in range(0, CHUNK, INNER):
                for dx in range(0, CHUNK, INNER):
                    if not mask >> ((dz // INNER) << 2 | (dy // INNER) << 1 | (dx // INNER)) & 1:
                        self.n_skipped += 1
                        continue
                    off, nb = (int(v) for v in idx[(z0 + dz) % SHARD // INNER, (y0 + dy) % SHARD // INNER,
                                                   (x0 + dx) % SHARD // INNER])
                    if off == ABSENT and nb == ABSENT:
                        self.n_absent += 1
                        continue
                    blocks.append((off, nb, dz, dy, dx))
        if not blocks:
            return k, None, 0
        blocks.sort()
        runs = []
        for b in blocks:
            if runs and runs[-1][-1][0] + runs[-1][-1][1] == b[0]:
                runs[-1].append(b)
            else:
                runs.append([b])
        out = np.zeros((CHUNK, CHUNK, CHUNK), np.uint8)
        got = 0
        for run in runs:
            a, e = run[0][0], run[-1][0] + run[-1][1]
            st, body = http_get(f"{self.vcd}/c/{s[0]}/{s[1]}/{s[2]}", expect_len=e - a,
                                headers={"Range": f"bytes={a}-{e - 1}"})
            assert st == 200, (k, s, a, e, st)
            for off, nb, dz, dy, dx in run:
                blk = self.vcdec(body[off - a: off - a + nb], INNER ** 3)
                out[dz:dz + INNER, dy:dy + INNER, dx:dx + INNER] = np.frombuffer(blk, np.uint8).reshape(INNER, INNER, INNER)
            got += e - a
        self.n_blocks += len(blocks)
        return k, out, got

    def _one(self, k: int):
        cz, cy, cx = unkey(k)
        if self.vcd is not None:
            return self._one_vcd(k, cz, cy, cx)
        st, body = http_get(f"{self.url}/{cz}/{cy}/{cx}", expect_len=CHUNK_BYTES)
        if st == 404:
            return k, None, 0
        return k, np.frombuffer(body, np.uint8).reshape(CHUNK, CHUNK, CHUNK), len(body)

    def ensure(self, keys, label: str = "") -> None:
        missing = [int(k) for k in keys if int(k) not in self.data]
        if not missing:
            return
        t0 = time.time()
        last = t0
        done = 0
        with ThreadPoolExecutor(self.threads) as ex:
            futs = [ex.submit(self._one, k) for k in missing]
            for fut in as_completed(futs):
                k, arr, nb = fut.result()
                self.data[k] = arr
                if k in self.ever:
                    self.refetch += 1
                self.ever.add(k)
                if arr is None:
                    self.n404 += 1
                else:
                    self.n200 += 1
                    self.bytes += nb
                done += 1
                now = time.time()
                if now - last > 60 or done == len(missing):
                    rate = self.bytes / 1e6 / max(1e-9, self.fetch_seconds + now - t0)
                    log(f"  fetch {label} {done}/{len(missing)} chunks, total {self.bytes/1e9:.2f} GB, "
                        f"{rate:.1f} MB/s avg, 404s {self.n404}")
                    last = now
        self.fetch_seconds += time.time() - t0

    def drop(self, keep) -> None:
        keep = set(int(k) for k in keep)
        for k in [k for k in self.data if k not in keep]:
            del self.data[k]

    def resident_bytes(self) -> int:
        return sum(CHUNK_BYTES for v in self.data.values() if v is not None)


# ----------------------------------------------------------------------------- surface

def bilerp(field, valid, gy, gx):
    """Bilinear sample of an (Hs, Ws, 3) field at the outer product of gy and gx.
    Valid only where all 4 corners are valid (villa core.bilinear_field_tile)."""
    Hs, Ws = valid.shape
    y0 = np.clip(np.floor(gy).astype(np.int64), 0, Hs - 1)
    x0 = np.clip(np.floor(gx).astype(np.int64), 0, Ws - 1)
    y1 = np.minimum(y0 + 1, Hs - 1)
    x1 = np.minimum(x0 + 1, Ws - 1)
    wy = (gy - y0)[:, None, None]
    wx = (gx - x0)[None, :, None]
    ok = (valid[np.ix_(y0, x0)] & valid[np.ix_(y0, x1)] & valid[np.ix_(y1, x0)] & valid[np.ix_(y1, x1)])
    f00, f01 = field[np.ix_(y0, x0)], field[np.ix_(y0, x1)]
    f10, f11 = field[np.ix_(y1, x0)], field[np.ix_(y1, x1)]
    out = (f00 * (1 - wx) + f01 * wx) * (1 - wy) + (f10 * (1 - wx) + f11 * wx) * wy
    ok &= np.isfinite(out).all(axis=-1)
    return out, ok


def vertex_normals(P, valid):
    """VC grid_normal_int at every interior vertex, border vertices and any vertex with an
    invalid self or +-1 neighbour get no normal."""
    Hs, Ws = valid.shape
    n = np.full((Hs, Ws, 3), np.nan)
    ok = np.zeros((Hs, Ws), bool)
    if Hs < 3 or Ws < 3:
        return n, ok
    xv = P[1:-1, 2:] - P[1:-1, :-2]
    yv = P[2:, 1:-1] - P[:-2, 1:-1]
    c = np.cross(xv, yv)
    norm = np.linalg.norm(c, axis=-1)
    good = (valid[1:-1, 1:-1] & valid[1:-1, 2:] & valid[1:-1, :-2] & valid[2:, 1:-1]
            & valid[:-2, 1:-1] & (norm > 1e-9))
    n[1:-1, 1:-1] = c / np.maximum(norm, 1e-12)[..., None]
    ok[1:-1, 1:-1] = good
    n[~ok] = np.nan
    return n, ok


class Surface:
    def __init__(self, X, Y, Z, scale_xy, normal_mode="nearest", px_shift=0.0):
        self.P = np.stack([X, Y, Z], axis=-1).astype(np.float64)
        self.Hs, self.Ws = X.shape
        self.valid = (X != -1.0) & np.isfinite(self.P).all(axis=-1)
        self.sx, self.sy = float(scale_xy[0]), float(scale_xy[1])
        # vc_render_tifxyz: full_size = lround(grid_size * render_scale / _scale), render_scale 1
        self.W = max(1, int(np.floor(self.Ws / self.sx + 0.5)))
        self.H = max(1, int(np.floor(self.Hs / self.sy + 0.5)))
        self.normal_mode = normal_mode
        self.px_shift = float(px_shift)
        if normal_mode == "nearest":
            self.vn, self.vn_ok = vertex_normals(self.P, self.valid)
        elif normal_mode != "bilinear":
            raise ValueError(normal_mode)

    def grid_coords(self, r0, r1, c0, c1):
        r = np.arange(r0, r1, dtype=np.float64) + self.px_shift
        c = np.arange(c0, c1, dtype=np.float64) + self.px_shift
        gy = self.sy * (r - 0.5 * (self.H - 1)) + 0.5 * self.Hs
        gx = self.sx * (c - 0.5 * (self.W - 1)) + 0.5 * self.Ws
        return gy, gx

    def normals(self, gy, gx):
        if self.normal_mode == "nearest":
            iy = np.clip(np.floor(gy + 0.5).astype(np.int64), 0, self.Hs - 1)
            ix = np.clip(np.floor(gx + 0.5).astype(np.int64), 0, self.Ws - 1)
            return self.vn[np.ix_(iy, ix)], self.vn_ok[np.ix_(iy, ix)]
        ny = np.clip(gy, 1.0, max(self.Hs - 3.0, 1.0))
        nx = np.clip(gx, 1.0, max(self.Ws - 3.0, 1.0))
        px, a = bilerp(self.P, self.valid, ny, nx + 1.0)
        mx, b = bilerp(self.P, self.valid, ny, nx - 1.0)
        py, c = bilerp(self.P, self.valid, ny + 1.0, nx)
        my, d = bilerp(self.P, self.valid, ny - 1.0, nx)
        xv, yv = px - mx, py - my
        xn, yn = np.linalg.norm(xv, axis=-1), np.linalg.norm(yv, axis=-1)
        ok = a & b & c & d & (xn > 1e-9) & (yn > 1e-9)
        n = np.cross(xv / np.maximum(xn, 1e-12)[..., None], yv / np.maximum(yn, 1e-12)[..., None])
        nn = np.linalg.norm(n, axis=-1)
        ok &= nn > 1e-9
        return n / np.maximum(nn, 1e-12)[..., None], ok

    def tile_points(self, r0, r1, c0, c1, sign, layer_shift):
        """Sample points of one canvas tile: (sel, q) with q (31, M, 3) in xyz voxel units."""
        gy, gx = self.grid_coords(r0, r1, c0, c1)
        xyz, ok = bilerp(self.P, self.valid, gy, gx)
        n, nok = self.normals(gy, gx)
        ok &= nok
        sel = np.flatnonzero(ok.ravel())
        p = xyz.reshape(-1, 3)[sel]
        d = n.reshape(-1, 3)[sel] * float(sign)
        offs = np.arange(NUM_LAYERS, dtype=np.float64) - CENTER + float(layer_shift)
        q = p[None, :, :] + offs[:, None, None] * d[None, :, :]
        return ok, sel, q


def tiles_of(H, W, tile=TILE):
    return [(r0, min(r0 + tile, H), c0, min(c0 + tile, W))
            for r0 in range(0, H, tile) for c0 in range(0, W, tile)]


def chunk_keys(q, shape):
    """Exact set of chunks holding any of the 8 trilinear corners of the in-bounds samples."""
    flat = q.reshape(-1, 3)
    x, y, z = flat[:, 0], flat[:, 1], flat[:, 2]
    Z, Y, X = shape
    inb = (z >= 0) & (y >= 0) & (x >= 0) & (z < Z) & (y < Y) & (x < X)
    if not inb.any():
        return np.zeros(0, np.int64)
    fz = np.floor(z[inb]).astype(np.int64)
    fy = np.floor(y[inb]).astype(np.int64)
    fx = np.floor(x[inb]).astype(np.int64)
    keys = np.unique(key_of(fz >> 7, fy >> 7, fx >> 7))
    edge = ((fz & 127) == 127) | ((fy & 127) == 127) | ((fx & 127) == 127)
    if edge.any():
        ez, ey, ex = fz[edge], fy[edge], fx[edge]
        extra = []
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    zz, yy, xx = ez + dz, ey + dy, ex + dx
                    ib = (zz < Z) & (yy < Y) & (xx < X)  # VC: sampleInt returns 0 past the edge
                    extra.append(key_of(zz[ib] >> 7, yy[ib] >> 7, xx[ib] >> 7))
        keys = np.union1d(keys, np.unique(np.concatenate(extra)))
    return keys


BLOCK_MAX = 512 * 1024 * 1024    # voxels: larger sampling blocks are split by chunk cell (identical values)


def block_masks(q, shape):
    """BLOCK64: (chunk keys, 8-bit masks) of the 64^3 blocks holding any of the 8 trilinear corners of the in-bounds
    samples, bit (bz & 1) << 2 | (by & 1) << 1 | (bx & 1) of the block index inside its 128^3 chunk."""
    flat = q.reshape(-1, 3)
    x, y, z = flat[:, 0], flat[:, 1], flat[:, 2]
    Z, Y, X = shape
    inb = (z >= 0) & (y >= 0) & (x >= 0) & (z < Z) & (y < Y) & (x < X)
    if not inb.any():
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    f = np.floor(np.stack([z[inb], y[inb], x[inb]], 1)).astype(np.int64)
    edge = (f % INNER) == INNER - 1
    parts = [f // INNER]
    for c in ((0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)):
        c = np.array(c, np.int64)
        m = np.all(edge | (c == 0), axis=1)
        if m.any():
            parts.append((f[m] + c) // INNER)
    b = np.concatenate(parts)
    v = np.unique(key_of(b[:, 0] >> 1, b[:, 1] >> 1, b[:, 2] >> 1) * 8 + ((b[:, 0] & 1) << 2 | (b[:, 1] & 1) << 1 | (b[:, 2] & 1)))
    ck, inv = np.unique(v >> 3, return_inverse=True)
    return ck, np.bincount(inv, weights=(1 << (v & 7)).astype(np.float64)).astype(np.int64)


def sample_trilinear(q, cache: ChunkCache, keys):
    """VC sampleTrilinear on the cached chunks: float32 lerps x then y then z, 0 outside [0, shape)."""
    flat = q.reshape(-1, 3)
    x, y, z = flat[:, 0], flat[:, 1], flat[:, 2]
    Z, Y, X = cache.shape
    out = np.zeros(flat.shape[0], np.float32)
    inb = (z >= 0) & (y >= 0) & (x >= 0) & (z < Z) & (y < Y) & (x < X)
    if not inb.any():
        return out.reshape(q.shape[:-1])
    zi, yi, xi = z[inb], y[inb], x[inb]
    fz = np.floor(zi).astype(np.int64)
    fy = np.floor(yi).astype(np.int64)
    fx = np.floor(xi).astype(np.int64)
    z0, y0, x0 = int(fz.min()), int(fy.min()), int(fx.min())
    z1, y1, x1 = int(fz.max()) + 1, int(fy.max()) + 1, int(fx.max()) + 1  # inclusive, may equal shape
    D, Hb, Wb = z1 - z0 + 1, y1 - y0 + 1, x1 - x0 + 1
    if D * Hb * Wb > BLOCK_MAX:
        # a tile can hold points of pieces thousands of voxels apart, so one dense
        # block over their bounding box reached 59 GB and Linux refused it. Sample each chunk cell's points on their own
        # block instead: every point reads the same voxels with the same arithmetic, so the values are identical.
        cell = ((fz // CHUNK) * (1 << 21) + (fy // CHUNK)) * (1 << 21) + (fx // CHUNK)
        sub = np.zeros(zi.shape[0], np.float32)
        order = np.argsort(cell, kind='stable')
        bounds = np.flatnonzero(np.diff(cell[order])) + 1
        for g in np.split(order, bounds):
            sub[g] = sample_trilinear(np.stack([xi[g], yi[g], zi[g]], -1), cache, keys)
        out[inb] = sub
        return out.reshape(q.shape[:-1])
    block = np.zeros((D, Hb, Wb), np.uint8)  # voxels past the volume edge stay 0, as VC's sampleInt
    for k in keys:
        arr = cache.data[int(k)]  # KeyError here means the chunk plan missed a chunk: fail loudly
        if arr is None:
            continue
        cz, cy, cx = unkey(k)
        zs, ze = max(cz * CHUNK, z0), min(cz * CHUNK + CHUNK, z1 + 1)
        ys, ye = max(cy * CHUNK, y0), min(cy * CHUNK + CHUNK, y1 + 1)
        xs, xe = max(cx * CHUNK, x0), min(cx * CHUNK + CHUNK, x1 + 1)
        if zs >= ze or ys >= ye or xs >= xe:
            continue
        block[zs - z0:ze - z0, ys - y0:ye - y0, xs - x0:xe - x0] = \
            arr[zs - cz * CHUNK:ze - cz * CHUNK, ys - cy * CHUNK:ye - cy * CHUNK, xs - cx * CHUNK:xe - cx * CHUNK]
    bf = block.ravel()
    lz, ly, lx = fz - z0, fy - y0, fx - x0
    wz = (zi - fz).astype(np.float32)
    wy = (yi - fy).astype(np.float32)
    wx = (xi - fx).astype(np.float32)
    i000 = (lz * Hb + ly) * Wb + lx
    sz, sy = Hb * Wb, Wb
    c000 = bf[i000].astype(np.float32)
    c001 = bf[i000 + 1].astype(np.float32)
    c010 = bf[i000 + sy].astype(np.float32)
    c011 = bf[i000 + sy + 1].astype(np.float32)
    c100 = bf[i000 + sz].astype(np.float32)
    c101 = bf[i000 + sz + 1].astype(np.float32)
    c110 = bf[i000 + sz + sy].astype(np.float32)
    c111 = bf[i000 + sz + sy + 1].astype(np.float32)
    c00 = c000 + wx * (c001 - c000)
    c01 = c010 + wx * (c011 - c010)
    c10 = c100 + wx * (c101 - c100)
    c11 = c110 + wx * (c111 - c110)
    c0 = c00 + wy * (c01 - c00)
    c1 = c10 + wy * (c11 - c10)
    out[inb] = c0 + wz * (c1 - c0)
    return out.reshape(q.shape[:-1])


def to_uint8(v):
    return np.clip(v, 0.0, 255.0).astype(np.uint8)  # VC: clamp then T(v), truncation for uint8


# ----------------------------------------------------------------------------- render

def render_surface(surf: Surface, cache: ChunkCache, sign: float, layer_shift: float,
                   workers: int, cap_bytes: float, label: str, keep_float: bool = False):
    """Render all 31 layers. Returns (stack uint8 (31,H,W), valid (H,W), info, float stack or None)."""
    H, W = surf.H, surf.W
    tiles = tiles_of(H, W)
    t0 = time.time()

    def plan(t):
        r0, r1, c0, c1 = t
        _, _, q = surf.tile_points(r0, r1, c0, c1, sign, layer_shift)
        return chunk_keys(q, cache.shape), (block_masks(q, cache.shape) if BLOCK64 else None)

    with ThreadPoolExecutor(workers) as ex:
        planned = list(ex.map(plan, tiles))
    tile_keys = [p[0] for p in planned]
    if BLOCK64:
        masks = {}
        for _, (ck, mk) in planned:
            for k, m in zip(ck.tolist(), mk.tolist()):
                masks[k] = masks.get(k, 0) | m
        cache.masks = masks
    union = np.unique(np.concatenate(tile_keys)) if tile_keys else np.zeros(0, np.int64)
    t_plan = time.time() - t0
    log(f"  plan {label}: canvas {H}x{W}, {len(tiles)} tiles, {len(union)} chunks needed "
        f"({len(union) * CHUNK_BYTES / 1e9:.2f} GB if all present), {t_plan:.1f} s")

    # Batches of consecutive tiles whose chunk union fits half the cap (the rest is prefetch room).
    cap_chunks = max(64, int(cap_bytes // CHUNK_BYTES))
    batches, cur, cur_keys = [], [], np.zeros(0, np.int64)
    for i, ks in enumerate(tile_keys):
        nxt = np.union1d(cur_keys, ks)
        if cur and len(nxt) > cap_chunks // 2:
            batches.append((cur, cur_keys))
            cur, nxt = [], ks
        cur.append(i)
        cur_keys = nxt
    if cur:
        batches.append((cur, cur_keys))

    stack = np.zeros((NUM_LAYERS, H, W), np.uint8)
    fstack = np.zeros((NUM_LAYERS, H, W), np.float32) if keep_float else None
    valid = np.zeros((H, W), bool)
    t_compute = 0.0

    def work(i):
        r0, r1, c0, c1 = tiles[i]
        ok, sel, q = surf.tile_points(r0, r1, c0, c1, sign, layer_shift)
        h, w = r1 - r0, c1 - c0
        valid[r0:r1, c0:c1] = ok
        if sel.size == 0:
            return
        v = sample_trilinear(q, cache, tile_keys[i])
        buf = np.zeros((NUM_LAYERS, h * w), np.uint8)
        buf[:, sel] = to_uint8(v)
        stack[:, r0:r1, c0:c1] = buf.reshape(NUM_LAYERS, h, w)
        if fstack is not None:
            fb = np.zeros((NUM_LAYERS, h * w), np.float32)
            fb[:, sel] = v
            fstack[:, r0:r1, c0:c1] = fb.reshape(NUM_LAYERS, h, w)

    for b, (idx, keys) in enumerate(batches):
        nxt_keys = batches[b + 1][1] if b + 1 < len(batches) else np.zeros(0, np.int64)
        cache.drop(np.union1d(keys, nxt_keys))
        cache.ensure(keys, label=f"{label} batch {b + 1}/{len(batches)}")
        tc = time.time()
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(work, idx))
        t_compute += time.time() - tc
    info = dict(tiles=len(tiles), batches=len(batches), chunks_needed=int(len(union)),
                chunks_fetched_200=cache.n200, chunks_absent_404=cache.n404, refetches=cache.refetch,
                bytes_fetched=cache.bytes, blocks_skipped=cache.n_skipped, block64=BLOCK64, seconds_plan=round(t_plan, 2),
                seconds_fetch=round(cache.fetch_seconds, 2), seconds_compute=round(t_compute, 2),
                peak_cache_bytes_bound=int(min(len(union), cap_chunks) * CHUNK_BYTES))
    return stack, valid, info, fstack


# ----------------------------------------------------------------------------- transforms

TRANSFORMS = {
    "identity": lambda a: a,
    "flipud": lambda a: a[::-1, :],
    "fliplr": lambda a: a[:, ::-1],
    "rot180": lambda a: a[::-1, ::-1],
    "transpose": lambda a: a.T,                    # b[i, j] = a[j, i]
    "rot90ccw": lambda a: a.T[::-1, :],             # b[i, j] = a[j, n-1-i]  (np.rot90(a, 1))
    "rot90cw": lambda a: a.T[:, ::-1],              # b[i, j] = a[n-1-j, i]  (np.rot90(a, -1))
    "antitranspose": lambda a: a[::-1, ::-1].T,     # b[i, j] = a[n-1-j, n-1-i]
}


def pearson(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


# ----------------------------------------------------------------------------- io

def load_tifxyz(url_dir: str, dst: Path):
    for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
        fetch_small(f"{url_dir}/{name}", dst / name)
    meta = json.loads((dst / "meta.json").read_text())
    X, Y, Z = (tifffile.imread(dst / f"{a}.tif") for a in "xyz")
    if not (X.shape == Y.shape == Z.shape and X.ndim == 2):
        raise ValueError(f"tifxyz shapes {X.shape} {Y.shape} {Z.shape}")
    shas = {f"{a}.tif": sha256_file(dst / f"{a}.tif") for a in "xyz"}
    return meta, X, Y, Z, shas


def volume_shape(volume_url: str):
    st, body = http_get(volume_url + "/.zarray")
    za = json.loads(body)
    assert za["chunks"] == [CHUNK] * 3 and za["dtype"] == "|u1" and za["compressor"] is None, za
    assert za.get("dimension_separator") == "/" and za["order"] == "C" and za["fill_value"] == 0, za
    return tuple(za["shape"]), za
