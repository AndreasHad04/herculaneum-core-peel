# Single sheets inside crumpled scroll cores

The core of a scroll is where automated tracing stops: the sheets are folded, they touch, and a surface that starts well
crosses onto the next sheet after a few millimetres. The PHerc0358 First Letters prize was won on exactly such a core,
with a surface its authors peeled from the scan and corrected block by block. This repository has two ways to get
single-sheet surfaces inside a core box without a segmentation to start from, and measures both against that winning
surface (X5c, The Greek Library Team).

![one scan slice of the PHerc0358 core with the surfaces](figures/fig_slice.png)

| | needs | on the sheet of X5c | Studio's read against the read of X5c |
|---|---|---|---|
| face peel (`peel.py`) | nothing, no seed | 0.798 of the X5c nodes in the slab lie on a face | r 0.868 |
| growth along the normals of winding surface model v3 (`qsurf.py`) | one seed point | F 0.849 at 3 mm, 0.464 with the phase instead of the normals | r 0.824, 0.875, 0.839 |

The second one is new. Winding surface model v3 is normally used through its phase, whose level sets cross sheets in a
core. Its symmetric tensor output holds the sheet normal, and following that normal instead of the phase keeps a patch on
its sheet almost twice as well (F 0.849 against 0.464 over eight 3 mm patches). A short snap onto the model's sheet band
lifts the part 4.5 to 6 mm from the seed from 0.558 to 0.755 on the sheet.

![Studio on the winning surface and on ours, at the same 3D points](figures/fig_reads.png)

Blue marks places where the two surfaces are more than 4 voxels apart. The figure uses Studio's blended setting (stride 48),
the numbers its default tiling.

Studio's public weights read the same letters on our surfaces as on X5c. Three patches grown from a single seed each match
the read of X5c far above what chance pairings of the two maps give (r 0.82 to 0.88 against a 99th percentile of 0.31 to
0.54 over 200 random displacements).

**Limits.** All of this is measured on one core, the only one with a published surface to compare with. A grown patch is
trustworthy for about 3 mm around its seed and drifts after that. The peeled faces are much smaller on the two other
scrolls tried (PHerc0800 and Paris 4, all under 0.15 cm2). Neither method decides which patch belongs next to which.

## Q-normal surfaces from winding surface model v3

Winding surface model v3 predicts, besides its phase, a symmetric tensor Q at every voxel whose largest eigenvector is the
sheet normal. In the crumpled core of PHerc0358 that normal agrees with the surface of the winning First Letters entry
(X5c, The Greek Library Team) at a median |cos| of 0.998, while level sets of the phase cross sheets. `qsurf.py` grows
a surface from one seed by stepping only in the tangent plane of the Q normal: a square grid of cells 4 voxels apart is
filled wave by wave, each new cell takes the mean of its filled neighbours' predictions, and a cell stops where the
tensor is ambiguous (eigenvalue gap under 0.05), where its neighbours disagree by more than one cell (two sheets meet),
or at the edge of the field.

### Does it follow the sheet

Seeds on X5c inside the PHerc0358 core box, the grown cells scored against X5c (precision: cells within 4 voxels of X5c,
coverage: X5c nodes of the same footprint within 4 voxels of a cell, F their harmonic mean), against the same growth on
the phase gradient and against a flat plane through the seed.

| patch width | seeds | Q normal F | phase gradient F | flat plane F |
|---|---|---|---|---|
| 3.0 mm | 8 | 0.849 | 0.464 | not run |
| 6.0 mm | 8 | 0.706 | 0.396 | 0.072 |

How precision falls with distance from the seed (12 seeds, cells counted where X5c is within 60 voxels):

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

The comparison with X5c:

```
python qsurf_eval.py core358/fields.zarr X5c out.json --r 80 --arms q,phase,flat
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
The two figures show their surface X5c and what Studio reads on it. That surface is theirs, CC BY-NC 4.0
(github.com/l-pommeret/PHerc0358-first-letters), so the figures carry the same licence. The scan is PHerc0358 of the
Vesuvius Challenge open data.

