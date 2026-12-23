# Single sheets inside crumpled scroll cores

The core of a scroll is where automated tracing stops: the sheets are folded, they touch, and a surface that starts well
crosses onto the next sheet after a few millimetres. The obvious guide there is the phase of winding surface model v3. This
repository follows the other thing the model predicts, the normal of the sheet, and a patch stays on its sheet longer.

A patch grows from one seed point, with no segmentation to start from. Scored against surfaces that others published
(F of precision and coverage at 4 voxels, 1 when the patch lies on the published sheet everywhere):

| scroll | reference | patch | seeds | normals | normals, band snap | phase | flat plane | normals with snap better than phase |
|---|---|---|---|---|---|---|---|---|
| PHerc0358, crumpled core | X5c, the winners' surface | 3 mm | 24 | 0.741 | 0.760 | 0.439 | 0.213 | 23 of 24 |
| PHerc0358, crumpled core | X5c, the winners' surface | 6 mm | 7 | 0.737 | 0.845 | 0.384 | 0.106 | 7 of 7 |
| PHerc0139 | six published wraps, 23 to 28 | 3 mm | 36 | 0.763 | 0.824 | 0.600 | 0.215 | 30 of 36 |
| Paris 4, inner windings | published wraps 10 to 27 | 3 mm | 24 | 0.680 | 0.683 | 0.539 | 0.202 | 18 of 24 |
| Paris 4, inner windings | published wraps 10 to 27 | 6 mm | 24 | 0.542 | 0.598 | 0.425 | 0.108 | 20 of 24 |

![the seed with the median gain on Paris 4 and on PHerc0139](figures/fig_patches.png)

Left the scan slice with the published wrap and both patches, then the scan on each patch. Tinted places are more than 4
voxels off the published wrap. On the phase the papyrus fibres break where the patch climbs onto the next sheet. These are
the seeds with the median gain, not the best ones.

On 98 of these 115 patches the normals with the band snap beat the phase. Part of the reason is how a run is merged: its
phase needs all tiles to agree on sign and offset, the normal does not. The same 7 seeds on two runs over the PHerc0358 core
show it. With a box of 1152 voxels the phase scores 0.566, with a box of 768 voxels 0.771, while the normals (no snap) score
0.840 and 0.855.

![one scan slice of the PHerc0358 core with the surfaces](figures/fig_slice.png)

The second tool needs no seed at all: `peel.py` ports the face peel of the PHerc0358 winners (The Greek Library Team) and
finds sheet faces in a flat slab through the core. 0.798 of the X5c nodes in the slab lie on one of its faces, and Studio's
read of the matching face agrees with its read of X5c at r 0.868.

![Studio on the winning surface and on ours, at the same 3D points](figures/fig_reads.png)

Blue marks places where the two surfaces are more than 4 voxels apart. The figure uses Studio's blended setting (stride 48),
the numbers its default tiling.

Studio's public weights read the same letters on our surfaces as on X5c. Three patches grown from a single seed each match
the read of X5c far above what chance pairings of the two maps give (r 0.82 to 0.88 against a 99th percentile of 0.31 to
0.54 over 200 random displacements).

**Limits.** A grown patch is trustworthy for about 3 mm around its seed and drifts after that. The gain is largest in the
crumpled core of PHerc0358 and smaller where the sheets lie calmly. The published wraps used as reference are not perfect
themselves. The peeled faces are much smaller on the two other scrolls tried (PHerc0800 and Paris 4, all under 0.15 cm2).
Neither method decides which patch belongs next to which.

## Q-normal surfaces from winding surface model v3

Winding surface model v3 predicts, besides its phase, a symmetric tensor Q at every voxel whose largest eigenvector is the
sheet normal. In the crumpled core of PHerc0358 that normal agrees with the surface of the winning First Letters entry
(X5c, The Greek Library Team) at a median |cos| of 0.998, while level sets of the phase cross sheets. `qsurf.py` grows
a surface from one seed by stepping only in the tangent plane of the Q normal: a square grid of cells 4 voxels apart is
filled wave by wave, each new cell takes the mean of its filled neighbours' predictions, and a cell stops where the
tensor is ambiguous (eigenvalue gap under 0.05), where its neighbours disagree by more than one cell (two sheets meet),
or at the edge of the field.

### Does it follow the sheet

The table at the top comes from `qsurf_eval.py`: seeds on a published surface, the grown cells scored against the part of
that surface around the seed (precision: cells within 4 voxels of it, coverage: its nodes of the same footprint within 4
voxels of a cell, F their harmonic mean), against the same growth on the phase gradient and against a flat plane through
the seed. A patch that climbs onto the next winding counts as a miss. The records of every seed are in `results/`.

| scroll | volume | box, z y x | reference |
|---|---|---|---|
| PHerc0358 | 20250821151737, 9.362 um | 8832 to 9984, 3456 to 4608, 1920 to 3072 | X5c, The Greek Library Team |
| PHerc0139 | 20250728140407, 9.362 um | 6400 to 7552, 3456 to 4608, 2560 to 3712 | published wraps 23 to 28 |
| Paris 4 | 20260411134726, level 2, 9.6 um | 9408 to 10560, 2816 to 3968, 4288 to 5440 | published wraps 10 to 27 |

How precision falls with distance from the seed in the PHerc0358 core (12 seeds, no band snap, cells counted where X5c is
within 60 voxels):

| distance from seed | 0 to 1.5 mm | 1.5 to 3 mm | 3 to 4.5 mm | 4.5 to 6 mm |
|---|---|---|---|---|
| precision within 4 vx | 0.895 | 0.779 | 0.679 | 0.558 |
| cells grown | 1.00 | 1.00 | 0.96 | 0.86 |

So a patch holds one sheet closely near its seed and drifts toward the next sheet at its rim, and stricter growth rules
(neighbour agreement within half a cell, a higher eigenvalue gap floor) do not change that (at 4.5 to 6 mm 0.562 and 0.549 against 0.558).

A band snap pulls the rim back onto the sheet. Each newly grown cell moves along its Q normal toward the band head (the
v3 output that peaks on sheets): QB05 jumps to the band maximum within half a half-res voxel, QBC1 moves to the
band-weighted centroid within one half-res voxel. At 4.5 to 6 mm from the seed, on three independent seed draws
(precision within 4 vx of X5c, then the share of cells further than 12 vx):

| seed draw | seeds | no snap | QB05 | QBC1 |
|---|---|---|---|---|
| first | 12 | 0.558, 0.087 | 0.736, 0.090 | 0.755, 0.085 |
| second | 10 | 0.496, 0.107 | 0.678, 0.128 | 0.690, 0.118 |
| third | 12 | 0.465, 0.139 | 0.622, 0.146 | 0.699, 0.081 |

QBC1 holds the rim closest to the sheet on 3 of 3 draws (precision within 4 vx), against 0 for QB05 and 0 without a snap.

### Does it read

Three patches grown from X5c seeds with the most ink, rendered and read by Studio with its public tiling (128 px windows,
stride 96), compared with Studio's read of X5c at the same 3D points (cell means after a 9 px blur). The null pairs each
matched cell with an X5c node displaced 24 to 150 grid steps in a random direction, 200 draws per patch. The patches grow
without the band snap (`qsurf_read.py grow ... --snap 0`), then `render_face.py` and `read_studio.py` read them and
`qsurf_read.py compare` and `null` give the table.

| patch | r with the X5c read | null 95th percentile | null 99th percentile | null maximum |
|---|---|---|---|---|
| 1 | 0.824 | 0.424 | 0.543 | 0.583 |
| 2 | 0.875 | 0.224 | 0.305 | 0.409 |
| 3 | 0.839 | 0.382 | 0.486 | 0.497 |

The grown surfaces read the winners' letters as X5c does, far above what map structure alone gives.

## Face peel of flat core slabs

A crumpled core has no segmentation to start from. `planemesh.py` places a flat slab mesh through the core (one plane of
x, y or z, a node every 8 voxels, and the three plane families hold every sheet within about 55 degrees of one of their
normals). `peel.py` ports the PHerc0358 winners' `crossings.py` and `peel.py` (The Greek Library Team, MIT, their notice
kept) with no human seed: it renders a thick slab along the plane, finds every air to papyrus crossing in each pixel
column at sub-voxel precision in both directions, and grows faces from a coarse grid of seeds, a pixel joining a face
when one of its crossings lies close to the mean of its grown neighbours. `face2mesh.py` turns each face into a tifxyz
mesh that follows the face's own geometry, `flatten.py` flattens faces of 0.4 cm2 or more, and Studio reads every face
with its public tiling (`read_studio.py`).

### PHerc0358, against the winners' surface

| slab | X5c nodes inside the slab | nodes recovered by a face | share |
|---|---|---|---|
| ply3380b | 67,432 | 53,799 | 0.798 |

An X5c node counts as recovered when some face point lies within 2.5 vx of it. The face that coincides with X5c
(`ply3380b__fpup00`, 158,516 of its points on X5c) reads like X5c: Studio's read of the face against Studio's read of X5c at
the same 3D points gives r 0.868, and 0.888 after a 9 px blur.

### Other cores

| scroll | slab | faces | face area, cm2 |
|---|---|---|---|
| PHerc0800 | oz18378p000 | 12 | 0.042 to 0.142 |
| Paris 4 (2.4 um scan, level 1) | p4c12200p001L1 | 12 | 0.055 to 0.133 |

Every face in these two slabs stays under 0.15 cm2, so in their cores the peel finds sheet fragments far smaller
than one 4 cm2 First Letters region. The Q-normal surfaces of the next section grow larger single-sheet patches from one
seed each.

## Run it

Python 3.12 with the packages in `requirements.txt`. `qsurf.py` needs the fields that villa's
`atlas_surface/infer_volume.py` writes for a box with winding surface model v3 (`fields.zarr`, with its Q head), the
reads need Studio's `hf` folder and `model-ema.safetensors` from paranke/vesuvius-studio-multiscroll-cpt-20261023.
`VOLUME` below is
`https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr/0`.

Growth along the v3 normals, from a grid of seeds over a whole box, no reference needed:

```
python qsurf.py core358/fields.zarr patches --grid 48 --r 80 --voxel-um 9.362 --name PHerc0358__qs
```

The comparison with published surfaces (`--own` scores against the part of the mesh around the seed, which matters when one
mesh holds many windings, `--ref-div 4` is for a mesh in the voxels of the 2.4 um scan), then the reads on X5c:

```
python qsurf_eval.py core358/fields.zarr X5c.tifxyz out.json --r 40 --seeds 24 --space 40 --arms q,phase,flat --snap 1 --own
python qsurf_eval.py p139/fields.zarr PHerc0139/w025 out.json --r 40 --seeds 6 --arms q,phase,flat --snap 1 --own
python qsurf_eval.py paris4/fields.zarr PHercParis4/w010-027 out.json --r 40 --seeds 24 --space 60 --arms q,phase,flat --snap 1 --own --ref-div 4
python qsurf_read.py grow core358/fields.zarr X5c.tifxyz X5c.npy read358 --r 80 --snap 0
python render_face.py read358/qs0 VOLUME read358/stacks/qs0.npy 16
python read_studio.py STUDIO_HF model-ema.safetensors cuda read358/stacks/qs0.npy read358/maps/qs0.npy
python qsurf_read.py compare read358 X5c.tifxyz X5c.npy
python qsurf_read.py null read358 X5c.tifxyz X5c.npy
```

The face peel of one flat slab:

```
python planemesh.py slabs/PHerc0358 y 3380 1900 3600 9000 10800 template/meta.json ply3380b
python peel.py --mesh-dir slabs/PHerc0358/ply3380b --volume VOLUME --out peel/ply3380b --heights-only
MINPTS=12000 MAXFACES=6 SCROLL=PHerc0358 python face2mesh.py peel/ply3380b slabs/PHerc0358/ply3380b faces auto
python x5c_cover.py peel/ply3380b slabs/PHerc0358/ply3380b ref358
```

X5c itself and its images are in The Greek Library Team's release and are not copied here. `ref358` is a folder that
holds it as `X5c.tifxyz`.

## Licences

The code is MIT (see `LICENSE`). `peel.py` ports `crossings.py` and `peel.py` of The Greek Library Team, MIT, their notice is in `LICENSE`.
`fig_slice.png` and `fig_reads.png` show their surface X5c and what Studio reads on it. That surface is theirs, CC BY-NC 4.0
(github.com/l-pommeret/PHerc0358-first-letters), so the figures carry the same licence. `fig_patches.png` shows scans and
published wraps of the Vesuvius Challenge open data.

