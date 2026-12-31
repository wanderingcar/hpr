"""Generate a deterministic input with the same image patch at two places 30 m apart."""
from pathlib import Path

import numpy as np


def build(path):
    rng = np.random.default_rng(6193)
    uv = rng.uniform([65., 50.], [575., 430.], size=(180, 2))
    ray = np.column_stack(((uv-[320, 240])/500, np.ones(len(uv))))
    scene = ray*rng.uniform(6, 14, (len(uv), 1))
    # Seen from (0, 0, 0), landmarks 0-179 project to uv. Seen from (30, 0, 0), landmarks 180-359 do.
    xyz = np.vstack((scene, scene+[30, 0, 0]))
    refs = np.arange(50)
    cameras = np.zeros((52, 3))
    cameras[25:50, 0] = 30.
    cameras[51, 0] = 30.
    cameras[:50, 1] = np.tile(np.linspace(-2., 2., 25), 2)
    # Two cameras outside retrieval contribute landmarks to n only.
    tracks = ([np.arange(140)]*25 + [180+np.arange(120)]*25 +
              [np.arange(140, 180), np.arange(300, 360)])
    # 100 pairs support the first place and 74 the second. Each reference supplies 12 of them, so
    # the blocks solve different subsets and the same pair is often supplied more than once.
    key = np.r_[0:100, 0:74]
    lm = np.r_[0:100, 180:254]
    suppliers = ([np.sort((4*i+np.arange(12)) % 100) for i in range(25)] +
                 [100+np.sort((3*i+np.arange(12)) % 74) for i in range(25)])
    xy = (uv+rng.normal(0, 1.5, uv.shape))[key]
    # Five past centers at 0.2 m per second, 5 cm off the true path.
    past = np.column_stack((29.05+0.2*np.arange(5), np.zeros(5), np.full(5, 0.05)))
    np.savez_compressed(
        path, model="PINHOLE", width=640, height=480, params=[500., 500., 320., 240.],
        xyz=xyz, cameras=cameras, selected=np.arange(52),
        offsets=np.r_[0, np.cumsum([len(v) for v in tracks])], tracks=np.concatenate(tracks),
        refs=refs, cluster_ids=refs, cluster_ends=[25, 50], key=key, lm=lm, xy=xy,
        supplier=np.repeat(refs, 12), pair=np.concatenate(suppliers),
        time_ns=np.int64(5*10**9), past=past, past_times=np.arange(5, dtype=np.int64)*10**9)


if __name__ == "__main__":
    build(Path(__file__).with_name("synthetic.npz"))
