"""Make the input of run_demo.py for one query from a COLMAP map and HLoc HDF5 files.
The feature files must keep the keypoint numbering of the reconstructed map.
"""
import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pycolmap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import Map, Query, baseline, center, propose

TOP = 50    # retrieved references


def covisibility_clusters(rec, refs):
    """HLoc clustering. The traversal of original image IDs fixes the row order of the PnP inputs.

    Adapted from do_covisibility_clustering in hloc/localize_sfm.py of Hierarchical-Localization,
    https://github.com/cvg/Hierarchical-Localization, Apache License 2.0 (LICENSE-APACHE-2.0).
    Changes: shorter form, and the largest cluster comes first."""
    groups, used = [], set()
    for r in refs:
        if r in used:
            continue
        queue, comp = {r}, []
        while queue:
            u = queue.pop()
            if u in used:
                continue
            used.add(u)
            comp.append(u)
            adjacent = {obs.image_id for pt in rec.images[u].points2D if pt.has_point3D()
                        for obs in rec.points3D[pt.point3D_id].track.elements}
            # Keep these in-place set operations of HLoc. They determine the order of queue.pop().
            adjacent &= set(refs)
            adjacent -= used
            queue |= adjacent
        groups.append(comp)
    return sorted(groups, key=len, reverse=True)


def matched_keypoints(h, query, ref):
    """Query and reference keypoint indices of one stored image pair."""
    for a, b, swap in [(query, ref, False), (ref, query, True)]:
        for sep in ("/", "_"):
            pair = sep.join(k.replace("/", "-") for k in (a, b))
            if pair in h and "matches0" in h[pair]:
                v = h[pair]["matches0"][()]
                i = np.flatnonzero(v >= 0)
                return (v[i], i) if swap else (i, v[i])
    raise KeyError(f"Missing match for {query} and {ref}")


def convert(rec, meta, names, features, matches):
    """Arrays for run_demo.py. names lists the retrieved references in order, features and matches
    are open HDF5 files. meta holds the query name, camera, time and previous selected centers."""
    images = sorted(rec.images)
    index = {k: i for i, k in enumerate(images)}
    by_name = {im.name: int(i) for i, im in rec.images.items()}
    centers = np.array([rec.images[k].projection_center() for k in images])
    if len(set(names)) != len(names) or not names:
        raise ValueError("Expected distinct reference names in retrieval order")
    refs = [by_name[r] for r in names]
    at = lambda ids: np.array([index[i] for i in ids], dtype=int)
    data = []
    for r in refs:
        points = rec.images[r].points2D
        data += [(int(k), int(points[p].point3D_id), index[r])
                 for k, p in zip(*matched_keypoints(matches, meta["name"], rec.images[r].name))
                 if points[p].has_point3D()]
    if not data:
        raise ValueError("No 2D to 3D correspondences")
    triples = np.unique(np.asarray(data, dtype=np.int64), axis=0)
    pairs, pair = np.unique(triples[:, :2], axis=0, return_inverse=True)
    key, pid = pairs.T
    xy = (features[meta["name"]]["keypoints"][()][key]+0.5).astype(float)    # COLMAP pixel centers
    position = lambda ids: np.array([rec.points3D[int(i)].xyz for i in ids])
    q = Query(pycolmap.Camera(**meta["camera"]), at(refs), key, xy, np.arange(len(key)), pair.reshape(-1),
              triples[:, 2], [at(g) for g in covisibility_clusters(rec, refs)])
    # Keep the tracks of the retrieved cameras and of the map cameras around every candidate.
    # The candidates are solved only to find these cameras and are not stored.
    m = Map(position(pid), centers, {})
    keep = set(q.refs.tolist())
    for pose in propose(m, q, baseline(m, q)):
        keep.update(m.neighborhood(center(pose.matrix.round(9))))
    selected = np.array(sorted(keep))
    tracks = [np.unique([p.point3D_id for p in rec.images[images[i]].get_observation_points2D()]).astype(np.int64)
              for i in selected]
    flat = np.concatenate(tracks)
    ids = np.unique(np.concatenate((pid, flat)))
    remap = lambda x: np.searchsorted(ids, x).astype(np.int32)
    stamp = lambda t: -1 if t is None else t
    past = meta.get("history", dict(pos=[], times=[]))
    return dict(
        model=q.cam.model.name, width=q.cam.width, height=q.cam.height, params=q.cam.params,
        cameras=centers, xyz=position(ids), selected=selected,
        offsets=np.r_[0, np.cumsum([len(t) for t in tracks])], tracks=remap(flat),
        refs=q.refs, key=q.key, xy=q.xy, lm=remap(pid), supplier=q.supplier, pair=q.pair,
        cluster_ids=np.concatenate(q.clusters), cluster_ends=np.cumsum([len(c) for c in q.clusters]),
        time_ns=np.int64(stamp(meta.get("time_ns"))), past=np.array(past["pos"], float).reshape(-1, 3),
        past_times=np.array([stamp(t) for t in past["times"]], np.int64))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("map", "features", "matches", "pairs", "query", "out"):
        ap.add_argument(arg, type=Path)
    a = ap.parse_args()
    meta = json.loads(a.query.read_text())
    with a.pairs.open() as f:
        names = [r for q, r in (line.split() for line in f if line.strip()) if q == meta["name"]][:TOP]
    with h5py.File(a.features) as features, h5py.File(a.matches) as matches:
        arrays = convert(pycolmap.Reconstruction(a.map), meta, names, features, matches)
    np.savez_compressed(a.out, **arrays)
