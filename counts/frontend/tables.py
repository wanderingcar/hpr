"""Tables with other retrieval, features and matchers from the counts per sequence in counts.json.

python3 -IB counts/frontend/tables.py
"""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import interval, points, run, signed

DATA = json.loads((HERE/"counts.json").read_text())
SCOPES = {"Gangnam B1": ["Gangnam B1"], "Hyundai B1": ["Hyundai B1"], "Both B1 datasets": ["Hyundai B1", "Gangnam B1"]}


def counts(scope, setting, retrieval="MegaLoc 50"):
    """Counts per sequence of one setting, as a dictionary of columns."""
    rows = [r for s in SCOPES[scope] for r in DATA["counts"][s][retrieval+" "+setting]]
    c = dict(zip(DATA["columns"], np.array(rows).T))
    assert (c["hpr_correct"]-c["hloc_correct"] == c["C"]-c["E"]).all() and (c["C"] <= c["with_correct_candidate"]).all()
    return c


def change(c):
    return interval(points(c["C"]-c["E"], c["queries"]), 2)


def outcome(c):
    """HLoc, HPR, failures with a correct candidate, corrected and new failures and the change."""
    return [*(f"{c[k].sum():,}" for k in ("hloc_correct", "hpr_correct", "with_correct_candidate", "C", "E")), change(c)]


def tables():
    out = {"front": []}
    for retrieval, m in [(r, m) for r in ("MegaLoc 50", "MegaLoc 30", "NetVLAD 30") for m in ("LightGlue", "Mutual NN")]+[("MegaLoc 50", "LoMa-B")]:
        c = counts("Both B1 datasets", m, retrieval)
        recall = [f"{100*c[k].sum()/c['queries'].sum():.2f}" for k in ("hloc_correct", "hpr_correct")]
        out["front"].append([*retrieval.split(), m.replace("LoMa-B", "LoMa-B$^\\ast$"), *recall, c["C"].sum(), c["E"].sum(), change(c)])
    return out


def text():
    """Numbers of the text that no table shows as such."""
    show = lambda t: "{:.2f} [{:.2f}, {:.2f}]".format(*t)
    new = [counts("Both B1 datasets", "Mutual NN", r)["E"].sum() for r in ("MegaLoc 30", "NetVLAD 30")]
    b1 = [counts("Gangnam B1", m) for m in ("LightGlue", "LoMa-B")]
    return {"New failures on both B1 datasets with K = 30 and mutual nearest neighbors, MegaLoc and NetVLAD": f"{new[0]} and {new[1]}",
            "Queries of both B1 datasets": f"{counts('Both B1 datasets', 'LightGlue')['queries'].sum():,}"}


if __name__ == "__main__":
    run(tables(), text())
