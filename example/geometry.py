"""From a table of 2D-3D matches and an SfM map in meters to a camera pose with HPR.

No reference poses, success labels, precomputed PnP solutions or landmark counts are inputs.
All landmark and camera indices below refer to arrays of the current map.
Poses are 3x4 matrices [R | t] from world to camera. The center is -R^T t.
"""
from dataclasses import dataclass

import numpy as np
import pycolmap
from scipy.spatial import cKDTree

BLOCK = 5            # retrieved references per PnP call on a block
RADIUS = 10.         # meters, map cameras that define the local landmarks of a candidate
MAX_ERROR = 12.      # pixels of the original image, in the refinement pixels of the resized image
CLUSTER = {"ransac": {"max_error": MAX_ERROR}}   # HLoc settings for the covisibility clusters
BLOCK_PNP = {"ransac": {"max_error": MAX_ERROR, "min_inlier_ratio": 0.1, "max_num_trials": 1000,
                        "dyn_num_trials_multiplier": 3., "confidence": 0.99999}}
FIXED_CAMERA = {"refine_focal_length": False, "refine_extra_params": False}

FEATURE_SIDE = 1024  # pixels, longer image side at feature detection
ROUNDS = 20          # limit of the repeated refinement
MAX_SHIFT = 1.       # meters, larger corrections are rejected


@dataclass
class Query:
    cam: object
    refs: np.ndarray          # map camera indices in retrieval order
    key: np.ndarray           # query keypoint of each distinct (keypoint, landmark) pair
    xy: np.ndarray            # image coordinates of the pairs
    lm: np.ndarray            # landmark indices of the pairs
    pair: np.ndarray          # pair index of each match
    supplier: np.ndarray      # map camera that supplies this match
    clusters: list            # covisibility components of the references, ordered as in HLoc


@dataclass
class Pose:
    matrix: np.ndarray
    inliers: int
    source: str

    @property
    def center(self):
        return center(self.matrix)


class Map:
    def __init__(self, xyz, cameras, tracks):
        self.xyz = xyz            # landmarks
        self.cameras = cameras    # camera centers
        self.tracks = tracks      # landmark indices seen by each camera
        self.tree = cKDTree(cameras)

    def neighborhood(self, c):
        """Map cameras within RADIUS of c, or of the nearest camera if there are none."""
        return (self.tree.query_ball_point(c, RADIUS) or
                self.tree.query_ball_point(self.cameras[self.tree.query(c)[1]], RADIUS))

    def local(self, c):
        """Distinct landmarks seen by the cameras in the neighborhood of c."""
        seen = np.zeros(len(self.xyz), bool)
        for i in self.neighborhood(c):
            seen[self.tracks[i]] = True
        return np.flatnonzero(seen)


def center(matrix):
    return -matrix[:, :3].T @ matrix[:, 3]


def solve(m, q, rows, name, options):
    """PnP on the given pairs with nonlinear refinement, or None."""
    if len(rows) < 4:
        return None
    pycolmap.set_random_seed(0)
    r = pycolmap.estimate_and_refine_absolute_pose(
        q.xy[rows], m.xyz[q.lm[rows]], q.cam,
        estimation_options=options, refinement_options=FIXED_CAMERA)
    if r is None:
        return None
    a = np.asarray(r["cam_from_world"].matrix(), float)[:3].copy()
    return Pose(a, int(r["num_inliers"]), name) if np.isfinite(a).all() else None


def cluster_rows(q, ids):
    """Pairs of one covisibility cluster in the row order of HLoc, which affects RANSAC sampling.

    Keypoints follow their first supplying image, then the pairs of a keypoint do the same."""
    rank = {int(x): i for i, x in enumerate(ids)}
    mask = np.isin(q.supplier, ids)
    pc = q.pair[mask]
    rows = np.unique(pc)
    if not len(rows):
        return rows
    first = np.full(len(q.key), len(ids), dtype=int)
    np.minimum.at(first, pc, [rank[int(r)] for r in q.supplier[mask]])
    keys, inv = np.unique(q.key[rows], return_inverse=True)
    key_first = np.full(len(keys), len(ids), dtype=int)
    np.minimum.at(key_first, inv.reshape(-1), first[rows])
    return rows[np.lexsort((first[rows], q.key[rows], key_first[inv.reshape(-1)]))]


def baseline(m, q):
    """One pose per covisibility cluster. The HLoc output, with the most inliers, comes first."""
    poses = [solve(m, q, cluster_rows(q, g), f"cluster-{j}", CLUSTER) for j, g in enumerate(q.clusters)]
    poses = [p for p in poses if p is not None]
    if not poses:
        return []
    i = int(np.argmax([p.inliers for p in poses]))
    return [poses[i]] + poses[:i] + poses[i+1:]


def blocks(q):
    """Distinct pairs supplied by each run of BLOCK consecutive references in retrieval order."""
    return [np.unique(q.pair[np.isin(q.supplier, q.refs[j:j+BLOCK])]) for j in range(0, len(q.refs), BLOCK)]


def propose(m, q, clusters):
    """Ordered candidates: HLoc output, block poses, all other cluster poses."""
    poses = [solve(m, q, rows, f"block-{j}", BLOCK_PNP) for j, rows in enumerate(blocks(q))]
    return clusters[:1] + [p for p in poses if p is not None] + clusters[1:]


def project(cam, matrix, xyz):
    """Pixel coordinates, or NaN for points that are not in front of the camera."""
    pc = xyz @ matrix[:, :3].T + matrix[:, 3]
    uv = np.full((len(pc), 2), np.nan)
    ok = pc[:, 2] > 1.e-6
    if ok.any():
        uv[ok] = np.asarray(cam.img_from_cam(pc[ok]), float).reshape(-1, 2)
    return uv


def count_landmarks(m, q, pose):
    """Counts (k, n): n local landmarks project into the image, k of them have a match within 12 pixels."""
    a = pose.matrix.round(9)  # The evaluation stored pose matrices to nine decimal places.
    ids = m.local(center(a))
    u, v = project(q.cam, a, m.xyz[ids]).T
    projected = ids[(u >= 0) & (u < q.cam.width) & (v >= 0) & (v < q.cam.height)]
    error = np.linalg.norm(project(q.cam, a, m.xyz[q.lm]) - q.xy, axis=1)
    near = np.unique(q.lm[error <= MAX_ERROR])
    return len(np.intersect1d(near, projected, assume_unique=True)), len(projected)


def matched_landmarks(q):
    """M, the number of distinct landmarks matched to the query by any retrieved reference."""
    return len(np.unique(q.lm))


def extend(m, q, clusters, rule, time_ns):
    """Add the block poses, count the landmarks of every candidate and select one."""
    candidates = propose(m, q, clusters)
    counts = np.array([count_landmarks(m, q, p) for p in candidates], dtype=int).reshape(-1, 2)
    matched = matched_landmarks(q)
    winner = rule.choose([p.center for p in candidates], counts[:, 0], counts[:, 1], matched, time_ns)
    return dict(candidates=candidates, counts=counts, matched=matched, winner=winner)


def refine(cam, matrix, key, xy, xyz):
    """Final pose refinement on the matches of all retrieved images, repeated until the matches stay the same.

    Each round keeps, for every query keypoint, the landmark with the smallest reprojection error if
    that error is within MAX_ERROR, and refines the pose on the kept pairs. It stops when the kept
    pairs no longer change. Pixels are those of the resized image used for feature detection."""
    pixel = max(1., max(cam.width, cam.height) / FEATURE_SIDE)
    options = {"loss_function_scale": pixel, **FIXED_CAMERA}
    a, kept = matrix, None
    for _ in range(ROUNDS):
        error = np.linalg.norm(project(cam, a, xyz) - xy, axis=1)
        order = np.lexsort((error, key))    # NaN errors come last
        best = order[np.r_[True, np.diff(key[order]) != 0]]
        keep = np.zeros(len(error), bool)
        keep[best] = error[best] <= MAX_ERROR * pixel
        if keep.sum() < 4 or (kept is not None and np.array_equal(keep, kept)):
            break
        r = pycolmap.refine_absolute_pose(pycolmap.Rigid3d(a), xy, xyz, keep, cam, refinement_options=options)
        new = None if r is None else np.asarray(r["cam_from_world"].matrix(), float)[:3].copy()
        if new is None or not np.isfinite(new).all():
            break
        a, kept = new, keep
    return a if np.linalg.norm(center(a) - center(matrix)) <= MAX_SHIFT else matrix
