"""Table with RoMa v2 on all 360Loc night queries from the counts per sequence in counts.json, next to LightGlue from ../main.

python3 -IB counts/roma/tables.py
"""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import interval, points, run, total

DATA, MAIN, TEXT = (json.loads((HERE.parent/f).read_text()) for f in ("roma/counts.json", "main/counts.json", "main/text.json"))
ROWS = [i for i, s in enumerate(MAIN["sequences"]) if s["dataset"] == "360Loc night"]
QUERIES = np.array(DATA["queries"])
ACCURACY = {"0.1 m, 1 deg": r"$0.1\,\mathrm{m}/1^\circ$", "0.25 m, 2 deg": r"$0.25\,\mathrm{m}/2^\circ$", "1 m, 5 deg": r"$1\,\mathrm{m}/5^\circ$", "5 m, 10 deg": r"$5\,\mathrm{m}/10^\circ$"}
ARMS = {"cluster poses, image term alone": "Without previous outputs", "cluster poses, HLoc outputs": "Previous HLoc outputs", "cluster poses, HPR outputs": "Previous HPR outputs",
        "block poses, image term alone": "Without previous outputs", "block poses, HLoc outputs": "Previous HLoc outputs", "HPR": "Previous HPR outputs (HPR)"}


def lightglue():
    """The counts of main in the form of counts.json."""
    pick = lambda rows: [rows[i] for i in ROWS]
    sequences = pick(MAIN["sequences"])
    assert [s["sequence"] for s in sequences] == DATA["sequences"] and [s["queries"] for s in sequences] == DATA["queries"]
    refined = [np.array(pick(MAIN["thresholds"][f"refined, {t.split(',')[0]}"])) for t in ACCURACY]
    far = np.array(pick(TEXT["position error above 20 m"]["HLoc, HPR, only HPR, only HPR where HLoc is correct"]))
    return {"correct_before_refinement": {"HLoc": [[s["hloc_correct"]] for s in sequences]},
            "with_correct_candidate": {"cluster": [s["with_correct_cluster_pose"] for s in sequences], "cluster or block": [s["with_correct_cluster_or_block_pose"] for s in sequences]},
            "corrected_and_new_failures": {a: pick(MAIN["corrected_and_new_failures"][a.replace("block poses, image", "image")]) for a in ARMS},
            "above_20_m": {"HLoc": far[:, 0], "HPR": far[:, 1]},
            "correct_after_refinement": {k: np.column_stack([r[:, j] for r in refined]) for j, k in enumerate(("HLoc", "HPR"))}}


def column(setting, kind, name):
    return np.array(setting[kind][name])


def net(setting, arm):
    v = column(setting, "corrected_and_new_failures", arm)
    return v[:, 0]-v[:, 1]


def tables():
    settings = [lightglue(), *DATA["confidence_thresholds"].values()]
    each = lambda label, f: [label, *(f(s) for s in settings)]
    both = lambda x: "{:,} and {:,}".format(*x)
    change = lambda s, i: column(s, "correct_after_refinement", "HPR")[:, i]-column(s, "correct_after_refinement", "HLoc")[:, i]
    return {"romaloc": [
        each("Failures of HLoc", lambda s: f"{(QUERIES-column(s, 'correct_before_refinement', 'HLoc')[:, -1]).sum():,}"),
        each("Upper bound, original candidates", lambda s: f"{column(s, 'with_correct_candidate', 'cluster').sum():,}"),
        each("Upper bound, with block poses", lambda s: f"{column(s, 'with_correct_candidate', 'cluster or block').sum():,}"),
        each("HPR, $C$ and $E$", lambda s: both(column(s, "corrected_and_new_failures", "HPR").sum(0))),
        each(r"Errors above $20\,\mathrm{m}$, HLoc and HPR", lambda s: both([column(s, "above_20_m", k).sum() for k in ("HLoc", "HPR")])),
        *(each(label, lambda s: interval(total(net(s, a)))) for a, label in ARMS.items()),
        *(each(label, lambda s: interval(points(change(s, i), QUERIES), 2)) for i, label in enumerate(ACCURACY.values()))]}


def text():
    show = lambda v: "{:,.0f} [{:,.0f}, {:,.0f}]".format(*total(v))
    half, fifth = (DATA["confidence_thresholds"][t] for t in ("0.5", "0.2"))
    blocks = lambda s, history: net(s, {"HPR outputs": "HPR", "none": "block poses, image term alone"}[history])-net(s, {"HPR outputs": "cluster poses, HPR outputs", "none": "cluster poses, image term alone"}[history])
    limit = lambda s: column(s, "with_correct_candidate", "cluster")
    correct = lambda s: column(s, "correct_before_refinement", "HLoc")[:, -1]+net(s, "HPR")
    for s in (half, fifth):
        assert (correct(s) == column(s, "correct_before_refinement", "HPR")[:, -1]).all() and s["no_pose"]["HLoc"] == s["no_pose"]["HPR"]
        assert total(net(s, "HPR")-limit(s))[1] > 0     # Section 5.1: the net gain stays significantly above the upper bound of the original candidates
    return {"Queries and sequences": f"{QUERIES.sum():,} and {len(QUERIES)}",
            "Net gain at a score threshold of 0.5 and 0.2": f"{show(net(half, 'HPR'))} and {show(net(fifth, 'HPR'))}",
            "Upper bound of the original candidates, 0.5 and 0.2": " and ".join(str(limit(s).sum()) for s in (half, fifth)),
            "Net gain minus this upper bound": " and ".join(show(net(s, "HPR")-limit(s)) for s in (half, fifth)),
            "Sequences with more correct poses, 0.5 and 0.2": " and ".join(str((net(s, "HPR") > 0).sum()) for s in (half, fifth)),
            "Position errors of HPR above 20 m, 0.5, 0.2 and LightGlue": ", ".join(str(column(s, "above_20_m", "HPR").sum()) for s in (half, fifth, lightglue()))}


if __name__ == "__main__":
    run(tables(), text())
