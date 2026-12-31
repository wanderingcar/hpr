# Selection rule

`pose_selection.py` takes an ordered list of candidate poses for each query and returns the zero-based index of the selected one. Run without arguments it does a short test. `replay.py` uses the optional [candidate files](../candidates/README.md) for 4Seasons and LaMAR from the supplementary archive.

## The rule

The score of a candidate is

    gamma * log(o + r) - log(d)

and the candidate with the highest score is selected. Ties go to the first one.

* o = k / sqrt(n * M) is the landmark overlap. n landmarks are in view of the pose, k of them have a match within 12 pixels of their projection, and M landmarks are matched to the query in total.
* d is the median distance in meters from the candidate center to the constant-velocity predictions of all pairs among the centers of the last five outputs, but at least 1e-6. With fewer than two previous outputs, or without a finite prediction, only the first term counts.
* gamma and r are the parameters in `model.json`, fitted on Gangnam B2 of the NAVER LABS dataset.

## Use

Create one `HPR` object per sequence and process the queries in capture order. For each query call `choose(centers, k, n, matched, time_ns)` with

* `centers`: one camera center per candidate, in meters. The HLoc output comes first, then the poses of the reference blocks in retrieval order, then the other HLoc cluster poses. The order matters only for ties.
* `k`, `n`: the two counts of each candidate.
* `matched`: M, one number per query.
* `time_ns`: the capture time in integer nanoseconds, strictly increasing. Pass None throughout a sequence whose timestamps are missing or repeat. The order of the queries then replaces the time.

~~~python
from pose_selection import HPR

s = HPR()
for i in range(5):
    s.choose([[i, 0, 0], [100, 0, 0]], [10, 9], [100, 100], 40, time_ns=i * 10**9)
j = s.choose([[100, 0, 0], [5.1, 0, 0]], [10, 9], [100, 100], 40, time_ns=5 * 10**9)
assert j == 1
~~~

Run your own script without `-I`, or add this directory to `sys.path` as `replay.py` does.

An empty list of candidates returns None and leaves the list of previous outputs unchanged. The selected pose is not yet the final pose. `refine` in `example/geometry.py` refines it on the matches of all retrieved images. Do not pass the refined center back to the rule.

## Parameters for your own data

`fit.py` fits gamma and r to your own candidates. It needs SciPy and takes a NumPy file in the format of `candidates/README.md`, without `position`. The queries need reference poses, because the fit reads `thresholds_met`. Write the two values into `model.json` to use them.

    python3 -IB selection_rule/fit.py my_candidates.npz
