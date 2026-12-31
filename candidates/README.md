# Candidate camera centers and scoring inputs

This folder describes the optional inputs for `selection_rule/replay.py` and `selection_rule/fit.py`. To replay the benchmark, copy `4seasons/` and `lamar/` from the supplementary archive’s `candidates/` folder into this directory. Keep the source and licence notices in each folder. The files contain camera centers and scoring inputs without rotations.

* For every query: `sequence` (index into `sequences`), `time_ns` (capture time in nanoseconds, -1 for sequences without usable timestamps), `matched` (M, the number of distinct landmarks matched to the query) and `candidates` (number of candidates).
* For every candidate, query after query: `center` (camera center in meters), `k`, `n`, `thresholds_met` and `from_block`. The pose that HLoc returns comes first, then the poses from blocks of five retrieved images (`from_block`), then the other cluster poses of HLoc.
* `n` is the number of map landmarks in view of the pose, and `k` the number of these with a match within 12 pixels of their projection.
* `thresholds_met` counts how many of four thresholds the pose meets before the refinement: 5 m and 10 degrees, 1 m and 5 degrees, 0.25 m and 2 degrees, 0.1 m and 1 degree. A pose that meets one also meets all wider ones.
* `sequences` holds the names of the sequences and `position` their places in `counts/main/counts.json`. A name gives the original name of a sequence, or a building and device, with a running number.
* A constant whole number of meters was subtracted from the centers of each sequence. The rule uses only distances.
