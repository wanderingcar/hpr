"""Tables with the queries sampled from 16 scenes, computed from the counts per sequence in counts.json.

python3 -IB counts/windows/tables.py
"""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import interval, number, points, run

DATA = json.loads((HERE/"counts.json").read_text())


def tables():
    out = {"windows": [], "windowmaps": []}
    for name, rows in DATA["counts"].items():
        c = dict(zip(DATA["columns"], np.array(rows).T))
        assert (c["hpr_correct"]-c["hloc_correct"] == c["C"]-c["E"]).all()
        s = {k: int(v.sum()) for k, v in c.items()}
        cells = [f"{s['hloc_correct']:,}", f"{s['hpr_correct']:,}", s["C"], s["E"], interval(points(c["C"]-c["E"], c["queries"]), 2), f"{s['hloc_missing']}/{s['hpr_missing']}"]
        if ", " in name:    # retrieval and matcher on the original maps
            out["windows"].append([name.split(", ")[1].replace(" v2", "").replace("-Refine", ""), *cells])
        else:               # feature, matcher of the map and matcher of the query on rebuilt maps
            feature, matchers = name.split()
            out["windowmaps"].append([feature if matchers == "LG/LG" else "", *matchers.split("/"), *cells])
    return out


def gain(rows, names=None):
    """Change in percentage points with its interval. Sequences with the same name are resampled together."""
    v = np.array(rows)
    names = np.arange(len(v)) if names is None else np.asarray(names)
    v = np.array([v[names == n].sum(0) for n in dict.fromkeys(names.tolist())])
    return points(v[:, 3]-v[:, 4], v[:, 0])


def recordings():
    names = {s["sequence"]: s["recording"] for s in json.loads((HERE.parent/"main/counts.json").read_text())["sequences"]}
    return [names[s["sequence"]] for s in DATA["sequences"]]


def text():
    """Queries, and how many settings have a significant gain."""
    site = [s["site"] for s in DATA["sequences"]]
    significant = lambda name, *units: all(gain(DATA["counts"][name], u)[1] > 0 for u in units)
    original, rebuilt = ([k for k in DATA["counts"] if (", " in k) == x] for x in (True, False))
    return {"Queries and scenes": f"{np.array(DATA['counts']['NetVLAD 30, LightGlue'])[:, 0].sum():,} and {len(set(site))}",
            "Queries of 4Seasons": f"{sum(r[0] for r, s in zip(DATA['counts']['NetVLAD 30, LightGlue'], DATA['sequences']) if s['dataset'] == '4Seasons')}",
            "Original maps, settings with a significant gain": f"{sum(significant(k, None) for k in original)} of {len(original)}",
            "Rebuilt maps, settings with a significant gain, also when whole scenes are resampled": f"{sum(significant(k, None, site) for k in rebuilt)}"}


if __name__ == "__main__":
    run(tables(), text())
