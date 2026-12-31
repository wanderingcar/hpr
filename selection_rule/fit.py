"""Fit the two parameters of the selection rule to a file of candidates with reference poses. NumPy and SciPy.

python3 -IB selection_rule/fit.py FILE    FILE has the format of candidates/README.md

r is the mean landmark overlap of all candidates. gamma maximizes the softmax probability of the
correct candidates, whose score adds the standardized image and history terms, with one more outcome for queries
without a correct candidate. The history term first uses the previous HLoc outputs, then the outputs of HPR with the
current weights, until the selected poses repeat.
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pose_selection import HPR, history_distance, landmark_overlap
from replay import queries


def terms(data, rule_of, hloc_outputs=False):
    """History term -ln d of every candidate, NaN without predictions, and the index of the pose selected for every query."""
    values, picks, last = [], [], None
    for name, time, matched, center, k, n, _ in data:
        if name != last:
            last, rule = name, rule_of()
        d = history_distance(rule.pos, rule.times, time, center)
        values.append(np.full(len(k), np.nan) if d is None else -np.log(np.maximum(d, rule.floor)))
        if hloc_outputs:     # Only the first candidate, the HLoc output, enters the list.
            rule.choose(center[:1], k[:1], n[:1], matched, time)
            picks.append(0)
        else:
            picks.append(rule.choose(center, k, n, matched, time))
    return np.concatenate(values), np.array(picks)


def logit(v, h, correct, count, start):
    """Weights (w_v, w_h, w_0) that maximize the mean log probability of a correct outcome."""
    q = np.repeat(np.arange(len(count)), count)
    x = np.column_stack((v, h, np.zeros(len(v))))
    none = np.bincount(q, correct, len(count)) == 0

    def loss(w):
        u = x @ w
        top = np.maximum(np.maximum.reduceat(u, np.r_[0, np.cumsum(count)[:-1]]), w[2])
        p, p0 = np.exp(u-top[q]), np.exp(w[2]-top)
        total, right = p0+np.bincount(q, p), np.where(none, p0, np.bincount(q, p*correct))
        a = p/total[q]-np.where(correct, p/right[q], 0)
        gradient = x.T @ a
        gradient[2] = (p0/total-none).sum()
        return -np.log(right/total).mean(), gradient/len(count)
    return minimize(loss, start, jac=True, method="L-BFGS-B", options=dict(ftol=1e-14, gtol=1e-9)).x


def fit(path):
    data = [q for q in queries(path) if len(q[4])]
    overlap = np.concatenate([landmark_overlap(k, n, matched) for _, _, matched, _, k, n, _ in data])
    correct = np.concatenate([q[6] for q in data]) >= 1
    count = np.array([len(q[4]) for q in data])
    r = float(overlap.mean())
    v = np.log(overlap+r)

    def rule(w=None):
        s = HPR()
        s.r, s.gamma = r, 0. if w is None else w[0]*h_std/(w[1]*v_std)
        return s
    h, _ = terms(data, rule, hloc_outputs=True)
    v_mean, v_std, h_mean, h_std = v.mean(), v.std(), np.nanmean(h), np.nanstd(h)
    solve = lambda h, w: logit((v-v_mean)/v_std, np.nan_to_num((h-h_mean)/h_std), correct, count, w)
    w, earlier = solve(h, np.array([1., 1., 0.])), []
    for iteration in range(1, 31):
        h, picks = terms(data, lambda: rule(w))
        new = solve(h, w)
        same = bool(earlier) and np.array_equal(picks, earlier[-1])
        if same and np.abs(new-w).max() < 1e-4:
            w, stop = new, "converged"
            break
        if not same and any(np.array_equal(picks, p) for p in earlier):
            stop = "selected poses repeat"
            break
        earlier.append(picks)
        w, stop = new, "iteration limit"
    return dict(queries=len(data), candidates=len(v), r=r, gamma=float(rule(w).gamma), weights=w.tolist(), image_mean=float(v_mean), image_std=float(v_std),
                history_mean=float(h_mean), history_std=float(h_std), iterations=iteration, stop=stop)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    result = fit(Path(sys.argv[1]))
    print(json.dumps(result, indent=1))
    print("Write gamma and r into model.json to use them.", file=sys.stderr)
