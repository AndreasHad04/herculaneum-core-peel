"""read_studio.py: Studio's public inference on a rendered surface stack (render_face.py), used for every map here.

STACK.npy is a uint8 (31, H, W) render with plane 15 on the surface (Studio's recipe), planes 23 down to 8 go into
Studio in fp32. The default tiling is Studio's own default (128 px windows, stride 96, no blending), and STRIDE BLEND
select another one (for example 64 hann). OUT.npy holds the float32 ink probability map.
usage: python read_studio.py STUDIO_HF_DIR CHECKPOINT DEVICE STACK.npy OUT.npy [STRIDE BLEND]
"""
import sys
import tempfile
from pathlib import Path

import numpy as np


def main():
    hf, ckpt, dev, stack, out = sys.argv[1:6]
    stride = int(sys.argv[6]) if len(sys.argv) > 6 else 96
    blend = sys.argv[7] if len(sys.argv) > 7 else 'none'
    import torch
    sys.path.insert(0, str(Path(hf)))
    import inference as I
    net = I.load_model(str(ckpt), dev)
    net.eval()
    st = np.load(stack, mmap_mode='r')
    assert st.dtype == np.uint8 and st.shape[0] == 31, (st.dtype, st.shape)
    planes = np.ascontiguousarray(st[23:7:-1])
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        p = np.array(I.predict(net, planes, str(Path(tmp) / 'p.npy'), device=dev, batch_size=8, amp='fp32',
                               stride=stride, blend=blend), dtype=np.float32)
    assert p.shape == st.shape[1:] and np.isfinite(p).all(), p.shape
    np.save(out, p)


if __name__ == '__main__':
    main()
