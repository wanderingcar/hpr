"""Localize one query from its correspondence table and the map. No labels are read."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pycolmap

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/"selection_rule")]
from geometry import Map, Query, baseline, blocks, extend, refine
from pose_selection import HPR, history_distance, landmark_overlap, predictions


def check_components(m, q):
    """The clusters must be the connected components of the references under shared landmarks."""
    owner, parent = {}, {int(r): int(r) for r in q.refs}

    def root(r):
        while parent[r] != r:
            r = parent[r]
        return r

    for r in parent:
        for p in m.tracks[r].tolist():
            parent[root(r)] = root(owner.setdefault(p, r))
    groups = {}
    for r in parent:
        groups.setdefault(root(r), set()).add(r)
    if (sorted(map(sorted, groups.values())) != sorted(sorted(g.tolist()) for g in q.clusters)
            or any(len(a) < len(b) for a, b in zip(q.clusters, q.clusters[1:]))):
        raise ValueError("Clusters do not agree with the map tracks")


def read(z):
    try:
        cam = pycolmap.Camera(model=str(z["model"]), width=int(z["width"]), height=int(z["height"]), params=z["params"])
    except RuntimeError:
        raise ValueError(f"Unknown camera model {z['model']}") from None
    if not cam.verify_params():
        raise ValueError("Camera parameters do not fit the model")
    offsets, ids, tracks = z["offsets"], z["selected"], z["tracks"]
    if len(offsets) != len(ids)+1 or offsets[0] != 0 or offsets[-1] != len(tracks) or np.any(np.diff(offsets) < 0):
        raise ValueError("Invalid map track offsets")
    m = Map(z["xyz"], z["cameras"],
            {int(r): tracks[a:b] for r, a, b in zip(ids, offsets[:-1], offsets[1:])})
    refs = z["refs"]
    if len(set(refs)) != len(refs) or not set(refs) <= set(ids):
        raise ValueError("Missing or repeated map camera")
    q = Query(cam, refs, z["key"], z["xy"], z["lm"], z["pair"], z["supplier"],
              np.split(z["cluster_ids"], z["cluster_ends"][:-1]))
    if not (len(q.key) == len(q.lm) == len(q.xy) and len(q.supplier) == len(q.pair)
            and set(q.supplier) <= set(refs) and np.array_equal(np.unique(q.pair), np.arange(len(q.lm)))):
        raise ValueError("Invalid keypoint and supplier table")
    for r in refs:
        if not np.isin(q.lm[q.pair[q.supplier == r]], m.tracks[int(r)]).all():
            raise ValueError("Correspondence outside the supplying camera track")
    check_components(m, q)
    return m, q


def explain(result, rule, distance):
    """Counts, landmark overlap and score terms of every candidate."""
    (k, n), matched = result["counts"].T, result["matched"]
    image, history = rule.terms(k, n, matched, distance)
    if np.argmax(image+history) != result["winner"]:
        raise ValueError("Decision inconsistent with the reconstructed score")
    return [dict(k=int(k[i]), n=int(n[i]), share_of_predicted=k[i]/max(n[i], 1), share_of_matched=k[i]/max(matched, 1),
                 landmark_overlap=float(o), distance_m=None if distance is None else float(distance[i]),
                 image=float(image[i]), history=float(history[i]), score=float(image[i]+history[i]))
            for i, o in enumerate(landmark_overlap(k, n, matched))]


def infer(z):
    m, q = read(z)
    now, *times = [int(t) if t >= 0 else None for t in np.r_[z["time_ns"], z["past_times"]]]
    past = z["past"].reshape(-1, 3)
    s = HPR()
    s.pos, s.times = list(past), list(times)
    if len(times) != len(past) or len(past) > s.length:
        raise ValueError("Invalid list of previous outputs")
    clusters = baseline(m, q)
    result = extend(m, q, clusters, s, now)
    candidates, idx = result["candidates"], result["winner"]
    centers = np.array([p.center for p in candidates]).reshape(-1, 3)
    # Distances to the predictions from the outputs before this query.
    distance = history_distance(past, times, now, centers) if candidates else None
    groups = [len(g) for g in blocks(q) if len(g) >= 4]
    refined = lambda pose: refine(q.cam, pose.matrix, q.key, q.xy, m.xyz[q.lm]).tolist()
    return dict(
        map_cameras=len(m.cameras), cameras_with_tracks=len(m.tracks), landmarks=len(m.xyz),
        references=len(q.refs), pairs=len(q.lm), matched_landmarks=result["matched"], cluster_sizes=[len(g) for g in q.clusters],
        calls=len(groups), pairs_across_calls=sum(groups), time_ns=now,
        history_before=past.tolist(), times_before=times,
        predictions=predictions(past, times, now).tolist() if distance is not None else [],
        sources=[p.source for p in candidates], pnp_inliers=[p.inliers for p in candidates],
        centers=centers.tolist(), counts=result["counts"].tolist(),
        details=explain(result, s, distance) if candidates else [],
        selected_index=idx,
        selected_cam_from_world=candidates[idx].matrix.tolist() if candidates else None,
        cam_from_world=refined(candidates[idx]) if candidates else None,
        hloc_cam_from_world=refined(clusters[0]) if clusters else None,
        history_after=np.array(s.pos).reshape(-1, 3).tolist(), times_after=s.times)


def verify(answer, path):
    expected = json.loads(path.read_text())
    for k in ("selected_index", "sources", "counts", "matched_landmarks"):
        if answer[k] != expected[k]:
            raise ValueError("Mismatch in "+k)
    for k in ("centers", "selected_cam_from_world", "cam_from_world", "hloc_cam_from_world"):
        np.testing.assert_allclose(answer[k], expected[k], atol=1e-6, rtol=0, err_msg=k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--verify", type=Path, help="Check the result after the decision")
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as z:
        output = infer(z)
    if args.verify:
        verify(output, args.verify)
        print("Verified candidates, counts, decision and final poses.", file=sys.stderr)
    print(json.dumps(output, indent=2, allow_nan=False))
