"""Tables on temporal filters, predictions and capture intervals from the counts per sequence in counts.json.

python3 -IB counts/temporal/tables.py
"""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import number, points, run, total

DATA = json.loads((HERE/"counts.json").read_text())
COUNTS, CAMERAS = DATA["corrected_and_new_failures"], DATA["separate_hololens_cameras"]
DATASET = np.array([s["dataset"] for s in DATA["sequences"]])
FOUR = ["Gangnam B1", "Hyundai B1", "360Loc night", "4Seasons"]
SCOPES = {"four datasets": FOUR, "without 4Seasons": [s for s in FOUR if s != "4Seasons"], "LaMAR": ["LaMAR phones", "LaMAR HoloLens"], "both B1 datasets": ["Gangnam B1", "Hyundai B1"],
          "datasets with timestamps": ["Gangnam B1", "Hyundai B1", "4Seasons"], **{s: [s] for s in set(DATASET)}}
TIMES = ["original", "1 s", "2 s", "3 s", "4 s", "5 s", "10 s"]
OVERLAP, FRACTION = "landmark overlap", "matched fraction $k/n$"


def interval(t):
    """Sum and bounds. Bounds keep one decimal where rounding would hide on which side of zero they lie."""
    d = 0 if all((x > 0) == (round(x) > 0) and (x < 0) == (round(x) < 0) for x in t[1:]) else 1
    return f"${number(t[0], 0 if abs(t[0]-round(t[0])) < 1e-6 else 1)}\\ [{number(t[1], d)},{number(t[2], d)}]$"


def value(x):
    text = number(x, 0 if abs(x-round(x)) < 1e-6 else 1)
    return f"${text}$" if x < 0 else text.replace("{,}", ",")


def values(rows, scope):
    """Rows of the sequences in a scope as an array. Null marks a sequence on which a condition was not run."""
    return np.array([r for r, s in zip(rows, DATASET) if s in SCOPES[scope] and r is not None], float)


def net(method, scope, time="original", counts=COUNTS):
    v = values(counts[time][method], scope)
    return v[:, 0]-v[:, 1]


def minus(method, scope, time="original", counts=COUNTS):
    """Net gain of HPR minus that of another method."""
    return interval(total(net("HPR", scope, time, counts)-net(method, scope, time, counts)))


def shown(scope, time):
    """Whether all sequences of a scope were run at a minimum interval that changes its images."""
    ran = [m for m, s in zip(COUNTS[time]["HPR"], DATASET) if s in SCOPES[scope]]
    return all(x is not None for x in ran) and not (time == "2 s" and scope in ("Gangnam B1", "Hyundai B1", "both B1 datasets"))


def filters():
    methods = [("HPR", OVERLAP, "HPR"), ("HMM", FRACTION, "HMM, k/n"), ("HMM", OVERLAP, "HMM, landmark overlap"), ("MCL", OVERLAP, "MCL"),
               ("Maximum speed", "PnP inliers", "maximum speed, PnP inliers"), ("Maximum speed", OVERLAP, "maximum speed, landmark overlap")]
    both, cameras = [], []
    for name, image, m in methods:
        rows = {}
        for scope in ("four datasets", "LaMAR"):
            counts = COUNTS["original"][m]
            if scope == "four datasets" and m.startswith("maximum"):    # On 4Seasons the speed comes from the other sequences.
                counts = [b if b is not None else a for a, b in zip(counts, COUNTS["original"][m+", speed from the other recordings"])]
            v = values(counts, scope)
            rows[scope] = v[:, 0]-v[:, 1]
        cells = []
        for scope, d in rows.items():
            cells += [value(d.sum()), "--" if m == "HPR" else interval(total(net("HPR", scope)-d))]
        both.append([name, image, *cells])
        d, hpr = (separate(k) for k in (m, "HPR"))
        cameras.append([name, image, interval(total(d)), "--"] if m == "HPR" else [name, image, value(d.sum()), interval(total(hpr-d))])
    return both, cameras


def separate(method, time="original"):
    """Net gain on LaMAR with each HoloLens camera as its own sequence. The bootstrap keeps the four cameras of one HoloLens sequence together."""
    rows = [b if b is not None else a for a, b in zip(COUNTS[time][method], CAMERAS[time][method])]
    v = values(rows, "LaMAR")
    return v[:, 0]-v[:, 1]


def predictions():
    names = {"least-squares line": "Least-squares line", "least trimmed squares": "Least trimmed squares", "Theil-Sen line": "Theil--Sen line", "two-position velocity": "Two-position velocity",
             "last position": "Last position", "three previous outputs": "Three previous outputs", "four previous outputs": "Four previous outputs", "consecutive pairs only": "Consecutive pairs only",
             "image index as time": "Image index as time"}
    out = []
    for m, label in names.items():
        cells = []
        for scope, time in (("four datasets", "original"), ("LaMAR", "original"), ("datasets with timestamps", "5 s")):
            if m not in DATA["other_predictions"][time]:
                cells.append("--")
                continue
            v = values(DATA["other_predictions"][time][m], scope)
            cells.append(interval(total(net("HPR", scope, time)-v[:, 0]+v[:, 1])))
        out.append([label, *cells])
    return out


def by_interval():
    gains, others = [], []
    for scope, label in (("4Seasons", "4Seasons"), ("Gangnam B1", "Gangnam B1"), ("Hyundai B1", "Hyundai B1"), ("both B1 datasets", "Both B1 datasets"), ("LaMAR phones", "LaMAR phones")):
        times = [t for t in TIMES if shown(scope, t)]
        for t in times:
            head = [label if t == times[0] else "", "Original" if t == "original" else t.replace(" ", r"\,")]
            seconds, meters = DATA["median_interval_and_distance"][scope][t]
            c, e = values(COUNTS[t]["HPR"], scope).sum(0)
            gains.append([*head, f"{seconds:.2f}", f"{meters:.2f}", f"{c:,.0f}/{e:,.0f}", interval(total(net("HPR", scope, t))), minus("image term alone", scope, t), minus("HPR without block poses", scope, t)])
            others.append([*head, *(minus(m, scope, t) for m in ("HMM, k/n", "HMM, landmark overlap", "MCL")),
                           "--" if scope == "4Seasons" else minus("maximum speed, landmark overlap", scope, t)])     # walking speed, too low for a car
    return gains, others


def odometry():
    out = []
    for t in TIMES:
        row = ["Original" if t == "original" else t.replace(" ", r"\,"), interval(total(net("HPR", "4Seasons", t)))]
        for m in ("particle filter with VIO", "particle filter without odometry"):
            row += [interval(total(net(m, "4Seasons", t))), minus(m, "4Seasons", t)]
        out.append(row)
    # Section 5.4: HPR performs like the filter without odometry at the original interval and outperforms it at one and two seconds
    ahead = {t: total(net("HPR", "4Seasons", t)-net("particle filter without odometry", "4Seasons", t)) for t in ("original", "1 s", "2 s")}
    assert ahead["original"][1] <= 0 <= ahead["original"][2] and ahead["1 s"][1] > 0 and ahead["2 s"][1] > 0
    return out


def delay():
    out = []
    for scope, label in (("4Seasons", "4Seasons"), ("both B1 datasets", "Both B1 datasets"), ("LaMAR phones", "LaMAR phones")):
        for t in ("original", "2 s"):
            if not shown(scope, t):
                continue
            v = [(lambda x: x[:, 0]-x[:, 1])(values(DATA["delayed_outputs"][f"{t}, delay {d} s"], scope)) for d in ("0", "0.5", "1", "2", "3", "5")]
            out.append([label if t == "original" else "", "Original" if t == "original" else r"2\,s", value(v[0].sum()), *(interval(total(x)) for x in v[1:])])
    return out


FRAMES = DATA["frame_spacing_360loc"]
STRIDES = list(FRAMES["corrected_and_new_failures"])


def frames(method, k):
    """Net gain per sequence on 360Loc night when every q-th frame forms one part."""
    v = values(FRAMES["corrected_and_new_failures"][k][method], "360Loc night")
    return v[:, 0]-v[:, 1]


def original_limit():
    """Failures of HLoc on 360Loc night with a correct pose among the original candidates, per sequence, from main/counts.json."""
    seq = {s["sequence"]: s["with_correct_cluster_pose"] for s in json.loads((HERE.parent/"main/counts.json").read_text())["sequences"]}
    return np.array([seq[s["sequence"]] for s, d in zip(DATA["sequences"], DATASET) if d == "360Loc night"], float)


def spacing():
    """Rows of the table on 360Loc night with every q-th frame, and the conditions that the text states without numbers."""
    upper, lower = [], []
    limit = original_limit()
    for k in STRIDES:
        hpr = frames("HPR", k)
        c, e = values(FRAMES["corrected_and_new_failures"][k]["HPR"], "360Loc night").sum(0)
        upper.append([k, f"{FRAMES['median_distance_m'][k]:.2f}", f"{c:,.0f}/{e:,.0f}", interval(total(hpr)), *(interval(total(hpr-frames(m, k))) for m in ("image term alone", "HPR without block poses")),
                      interval(total(hpr-limit))])
        if "HMM, k/n" in FRAMES["corrected_and_new_failures"][k]:
            lower.append([k, *(interval(total(hpr-frames(m, k))) for m in ("HMM, k/n", "HMM, landmark overlap", "MCL"))])
    low = lambda m, k: total(frames("HPR", k)-(limit if m is None else frames(m, k)))[1]
    high = lambda m, k: total(frames("HPR", k)-(limit if m is None else frames(m, k)))[2]
    meters = {k: float(f"{FRAMES['median_distance_m'][k]:.2f}") for k in STRIDES}
    # Statements of the text without numbers: the margin over the upper bound is significant up to 3.81 m and not at 5.70 m, the block poses add significantly at every spacing,
    # HPR outperforms both HMMs and MCL up to every eighth frame and is not significantly different from the HMM with the landmark overlap at every sixteenth
    assert all(low(None, k) > 0 for k in STRIDES if meters[k] <= 3.81) and low(None, "12") <= 0 <= high(None, "12") and high(None, "16") < 0 < total(frames("HPR", "16"))[1]
    assert all(low("HPR without block poses", k) > 0 for k in STRIDES)
    hmms = [k for k in STRIDES if "HMM, k/n" in FRAMES["corrected_and_new_failures"][k]]
    assert all(low(m, k) > 0 for k in hmms if int(k) <= 8 for m in ("HMM, k/n", "HMM, landmark overlap", "MCL"))
    assert low("HMM, landmark overlap", "16") <= 0 <= high("HMM, landmark overlap", "16") and low("HMM, k/n", "16") > 0 and low("MCL", "16") > 0
    return upper+lower


def text():
    """Numbers of the text that no table shows."""
    show = lambda t, d=0: "{:,.{d}f} [{:,.{d}f}, {:,.{d}f}]".format(*t, d=d)
    n = np.array([s["queries"] for s in DATA["sequences"] if s["dataset"] in FOUR])
    best, late, hpr = (values(DATA["smoothing"][k], "four datasets") for k in ("best setting without delay", "best setting with five queries of delay", "HPR"))
    limit = lambda m, scope: show(total(net("HPR", scope)-net(m, scope)))
    seconds = lambda s: DATA['median_interval_and_distance'][s]['original'][0]
    kalman = {k: np.array(v) for k, v in DATA["kalman_filter"]["seconds_above_5m"].items()}
    chosen = [a if s == "4Seasons" else b for a, b, s in zip(COUNTS["original"][f"HMM, {OVERLAP}, settings from the other recordings"], COUNTS["original"][f"HMM, {OVERLAP}"], DATASET)]
    return {"HPR minus the HMM with the landmark overlap and, on 4Seasons, settings from the other sequences, 4Seasons and four datasets":
                " and ".join(show(total(net("HPR", s)-(lambda v: v[:, 0]-v[:, 1])(values(chosen, s)))) for s in ("4Seasons", "four datasets")),
            "Maximum speed fitted on B2, four datasets, HPR minus, inliers and landmark overlap": " and ".join(limit(f"maximum speed, {k}", "four datasets") for k in ("PnP inliers", OVERLAP)),
            "The same without 4Seasons, landmark overlap": limit(f"maximum speed, {OVERLAP}", "without 4Seasons"),
            "LaMAR phones, original interval": show(total(net("HPR", "LaMAR phones"))),
            "MCL on 4Seasons at ten seconds": "{:.1f} [{:.0f}, {:.0f}]".format(*total(net("MCL", "4Seasons", "10 s"))),
            "Net gain on 4Seasons": f"{net('HPR', '4Seasons').sum():.0f}", "Net gain on both B1 datasets": f"{net('HPR', 'both B1 datasets').sum():.0f}",
            "Seconds between consecutive queries, rounded, both B1 datasets and 4Seasons": f"{seconds('both B1 datasets'):.0f} and {seconds('4Seasons'):.1f}",
            "360Loc night with every fourth frame, net gain and HPR minus the upper bound of the original candidates": f"{show(total(frames('HPR', '4')))}, {show(total(frames('HPR', '4')-original_limit()))}",
            "Median distance in meters, 360Loc night with every fourth frame and both B1 datasets at the original interval":
                f"{FRAMES['median_distance_m']['4']:.2f} and {DATA['median_interval_and_distance']['both B1 datasets']['original'][1]:.2f}",
            "360Loc night, upper bound of the original candidates": f"{original_limit().sum():.0f}",
            "360Loc night, median distances up to which and from which HPR minus the upper bound is significant or not, and every sixteenth frame: HPR minus the upper bound and net gain":
                ", ".join(f"{FRAMES['median_distance_m'][k]:.2f}" for k in ("8", "12", "16"))+f", {show(total(frames('HPR', '16')-original_limit()))}, {show(total(frames('HPR', '16')))}",
            "360Loc night, smallest difference of HPR minus the maximum-speed constraint at every q of at least two, limit per query kept or times q, both image terms":
                show(min((total(frames("HPR", k)-frames(m, k)) for k in STRIDES if int(k) >= 2 and "HMM, k/n" in FRAMES["corrected_and_new_failures"][k]
                          for m in (f"maximum speed, {a}{b}" for a in ("PnP inliers", OVERLAP) for b in ("", ", limit times q"))), key=lambda t: t[0]))}


def tables():
    both, cameras = filters()
    gains, others = by_interval()
    return {"filters": both, "cameras": cameras, "forecast": predictions(), "seconds": gains, "secondsfilters": others, "vioseconds": odometry(), "delay": delay(), "spacing": spacing()}


if __name__ == "__main__":
    run(tables(), text())
