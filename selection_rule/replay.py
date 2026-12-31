"""Run the selection rule on the stored candidates of 4Seasons and LaMAR and count corrected and new failures.

python3 -IB selection_rule/replay.py

C counts failures of HLoc that are corrected and E new failures, at 5 m and 10 degrees before the pose refinement.
The counts of every sequence must equal those in counts/main/counts.json.
"""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pose_selection import HPR

FILES = {"4Seasons": "4seasons", "LaMAR": "lamar"}


def queries(path, extra=()):
    """Yield sequence name, time, M and the arrays center, k, n and thresholds_met of the candidates of every query."""
    with np.load(path) as z:
        z = {k: z[k] for k in z.files}
    end = np.cumsum(z["candidates"].astype(int))
    for q, (a, b) in enumerate(zip(end-z["candidates"], end)):
        t = int(z["time_ns"][q])
        yield (str(z["sequences"][z["sequence"][q]]), None if t < 0 else t, int(z["matched"][q]), *(z[k][a:b] for k in ("center", "k", "n", "thresholds_met")),
               *(z[k][a:b] for k in extra))


def replay(path):
    """Queries, correct HLoc poses, corrected failures C and new failures E of every sequence, and the failures with a correct
    pose among the original candidates and with the block poses added. An oracle choice would correct these."""
    out, last = {}, None
    for name, time, matched, center, k, n, met, block in queries(path, ("from_block",)):
        if name != last:
            last, rule = name, HPR()
        i = rule.choose(center, k, n, matched, time)
        hloc, hpr = (False, False) if i is None else (met[0] >= 1, met[i] >= 1)   # The first candidate is the HLoc output.
        out[name] = out.get(name, np.zeros(6, int))+[1, hloc, hpr and not hloc, hloc and not hpr, not hloc and (met[~block] >= 1).any(), not hloc and (met >= 1).any()]
    return out


def interval(values):
    """Sum with its 95% percentile interval over 2,000 bootstrap samples of complete sequences, in the order given."""
    draws = np.random.default_rng(0).integers(0, len(values), size=(2000, len(values)))
    low, high = np.percentile(np.asarray(values)[draws].sum(1), [2.5, 97.5])
    return f"{np.sum(values):,} [{low:,.0f}, {high:,.0f}]"


if __name__ == "__main__":
    data = json.loads((HERE.parent/"counts/main/counts.json").read_text())
    names = [s["sequence"] for s in data["sequences"]]
    stored = dict(zip(names, data["corrected_and_new_failures"]["HPR"]))
    for dataset, folder in FILES.items():
        path = HERE.parent / "candidates" / folder / "candidates.npz"
        if not path.is_file():
            raise SystemExit(f"Missing {path}. See candidates/README.md for the supplementary files.")
        result = replay(path)
        if any(stored[s] != v[2:4].tolist() for s, v in result.items()):
            raise SystemExit("Counts differ from counts/main/counts.json")
        rows = np.array([result[s] for s in sorted(result, key=names.index)])     # The order of the tables, on which the intervals depend.
        n, hloc, c, e, original, blocks = rows.sum(0)
        print(f"{dataset}: {n:,} queries in {len(rows)} sequences")
        print(f"  failures of HLoc                     {n-hloc:,}")
        print(f"  an oracle choice would correct       {original:,} with the original candidates, {blocks:,} with the block poses")
        print(f"  HPR corrects C and causes E          {c:,} and {e:,}")
        print(f"  net gain C - E                       {interval(rows[:, 2]-rows[:, 3])}")
        print(f"  net gain minus the original bound    {interval(rows[:, 2]-rows[:, 3]-rows[:, 4])}")
    print("C and E of every sequence equal those in counts/main/counts.json.")
    print("For the other datasets only the counts per sequence are given, in counts/.")
