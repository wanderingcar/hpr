"""Tables of the main experiments from the counts per sequence in counts.json, rules.json and text.json.

python3 -IB counts/main/tables.py
"""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import gain, interval, number, points, reduction, run, total

DATA, RULES, TEXT, LIMITS, MAPS, CAUSES = (json.loads((HERE/name).read_text()) for name in ("counts.json", "rules.json", "text.json", "limits.json", "maps.json", "causes.json"))
THRESHOLD, SEEDS = (json.loads((HERE/name).read_text()) for name in ("threshold.json", "seeds.json"))
DATASET = np.array([s["dataset"] for s in DATA["sequences"]])
FOUR = ["Gangnam B1", "Hyundai B1", "360Loc night", "4Seasons"]
LAMAR = sorted({s for s in DATASET if s.startswith("LaMAR")})
FURTHER = ["Boreas-RT", "LILocBench", "OpenLORIS-Scene", "Cambridge Landmarks", "Hyundai 1F and 4F"]
SCOPES = {"four datasets": FOUR, "without 4Seasons": [s for s in FOUR if s != "4Seasons"], "LaMAR": LAMAR, "other sequences": FURTHER,
          "LaMAR phones": [s for s in LAMAR if "phone" in s], "both B1 datasets": FOUR[:2], "datasets with timestamps": FOUR[:2]+FOUR[3:],
          **{s: [s] for s in FOUR+FURTHER}}
THRESHOLDS = {"5 m": r"$5\,\mathrm{m}/10^\circ$", "1 m": r"$1\,\mathrm{m}/5^\circ$", "0.25 m": r"$0.25\,\mathrm{m}/2^\circ$", "0.1 m": r"$0.1\,\mathrm{m}/1^\circ$"}
NAMES = {"no block poses": "Cluster poses only", "blocks of 5": r"\textbf{HPR, blocks of 5}", "blocks of 5 without other cluster poses": "Blocks of 5, no cluster poses", "blocks of 25": "HPR, blocks of 25", "blocks of 10": "HPR, blocks of 10", "blocks of 2": "HPR, blocks of 2",
         "single references": "HPR, single images", "random subsets of 5, first": "Random subsets of 5, first", "random subsets of 5, second": "Random subsets of 5, second",
         "repeated PnP": "Repeated PnP, all matches", "clusters of nearby cameras": "Clusters of nearby cameras", "HLoc clusters solved again": "HLoc clusters solved again"}
FORMS = {"HPR": r"\textbf{HPR, $k/\sqrt{nM}$}", "k/sqrt(n)": r"$k/\sqrt{n}$", "k/sqrt(M)": r"$k/\sqrt{M}$", "k/n": "$k/n$", "k": "$k$",
         "o/d": "$o/d$, no fitted parameters", "inliers with history term": r"(PnP inliers $+\,1)/d$", "image term alone": "Image term alone"}


def values(rows, scope):
    """Rows of the sequences in a scope as an array. A sequence on which a condition was not run holds null and is left out."""
    return np.array([r for r, s in zip(rows, DATASET) if s in SCOPES[scope] and r is not None])


def sequence(key, scope):
    return np.array([s[key] for s in DATA["sequences"] if s["dataset"] in SCOPES[scope]])


def net(name, scope="four datasets", part="corrected_and_new_failures"):
    v = values(DATA[part][name], scope)
    return v[:, 0]-v[:, 1]


def counts(name, scope="four datasets", part="corrected_and_new_failures"):
    """C, E and the net gain of a condition."""
    c, e = values(DATA[part][name], scope).sum(0)
    return [f"{c:,}", f"{e:,}", gain(c-e)]


def minus(name, scope="four datasets"):
    return interval(total(net("HPR", scope)-net(name, scope)))


def calls_and_pairs(name, scope):
    """Additional PnP calls per query and their 2D-3D matches in millions. None if the rule was not run on the scope."""
    if name == "no block poses":
        return 0, 0
    rows = [r for r, s in zip(RULES["pnp_calls_and_pairs"][name], DATASET) if s in SCOPES[scope]]
    return None if None in rows else np.array(rows).sum(0)/[sequence("queries", scope).sum(), 1e6]


def rule(name, scope, parameters="fitted_parameters"):
    v = values(RULES[parameters][name], scope)
    return v, v[:, 0]-v[:, 1]


def correctable(scope):
    """Failures of HLoc with a correct pose among its own candidates, and with the block poses added. An oracle choice would correct these."""
    return sequence("with_correct_cluster_pose", scope), sequence("with_correct_cluster_or_block_pose", scope)


def failures(scope):
    return sequence("queries", scope)-sequence("hloc_correct", scope)


def counts_and_limits(scope):
    """Sequences, queries, failures of HLoc and both upper bounds."""
    return [len(failures(scope)), *(f"{x.sum():,}" for x in (sequence("queries", scope), failures(scope), *correctable(scope)))]


def availability():
    share = lambda s: [rf"{x.sum():,} ({100*x.sum()/failures(s).sum():.0f}\%)" for x in correctable(s)]
    return [[name, *counts_and_limits(s)[:3], *share(s), *(f"{x:,}" for x in values(DATA["corrected_and_new_failures"]["HPR"], s).sum(0))] for s, name in [(s, s) for s in FOUR]+[("four datasets", "Four datasets")]]


def limit():
    out = []
    for s in ("four datasets", "without 4Seasons", *FOUR, "both B1 datasets", "LaMAR"):
        gain = net("HPR", s)
        out.append([s[0].upper()+s[1:], *counts_and_limits(s), f"{gain.sum():,}", interval(total(gain-correctable(s)[0])), "/".join(str((np.sign(gain) == x).sum()) for x in (1, 0, -1))])
    return out


ARMS = ["cluster poses, image term alone", "cluster poses, HLoc outputs", "cluster poses, HPR outputs"], ["image term alone", "block poses, HLoc outputs", "HPR"]


def block_effect(scope):
    """Gain of the block poses with the image term alone, with previous HLoc outputs and with previous HPR outputs."""
    return [net(b, scope)-net(a, scope) for a, b in zip(*ARMS)]


def candidates_and_history():
    out = []
    for s in ("four datasets", "LaMAR"):
        for name, arms, most in zip(("Original candidates", "With block poses"), ARMS, correctable(s)):
            out.append([name, f"{most.sum():,}", *(interval(total(net(a, s))) for a in arms)])
        out.append(["Effect of the block poses", "", *(interval(total(x)) for x in block_effect(s))])
    return out


def by_recording(v, scope):
    """Sums over the sequences that were captured together (key `recording`), one entry per unit."""
    names = sequence("recording", scope)
    return np.array([np.asarray(v)[names == n].sum(0) for n in dict.fromkeys(names)])


def with_recordings(label, v, scope):
    """A value with its interval when sequences are resampled one by one and jointly."""
    bounds = lambda x: "$[{},{}]$".format(*map(number, total(x)[1:]))
    return [label, f"${number(np.sum(v))}$", bounds(v), bounds(by_recording(v, scope))]


def refined_lead(scope):
    """Net gain of the refined HPR minus the upper bound of the refined original candidates."""
    c, e = values(DATA["after_refinement"]["HPR"], scope).T[:2]
    return c-e-values(next(iter(TEXT["limit after the refinement"].values())), scope)[:, 1]


def recordings():
    out = []
    for s in ("four datasets", "without 4Seasons", "360Loc night", "LaMAR"):
        effect = block_effect(s)
        out += [with_recordings(*x, s) for x in (("Net gain of HPR", net("HPR", s)), ("HPR minus the original bound", net("HPR", s)-correctable(s)[0]),
                                                 *([("HPR minus the original bound, both refined", refined_lead(s))] if s != "360Loc night" else []), ("Block poses, image term alone", effect[0]),
                                                 ("Block poses, previous HPR outputs", effect[2]), ("Difference of these two", effect[2]-effect[0]))]
    return out


def maps():
    """Maps and queries of the evaluation, from maps.json."""
    months = {"01": "Jan.", "04": "Apr.", "08": "Aug.", "11": "Nov.", "12": "Dec."}
    date = lambda x: " and ".join(rf"{months[m.split('-')[1]]}\ {m.split('-')[0]}" for m in x)
    size = lambda x: "$"+x.replace(" x ", r"\times")+"$"
    words = {1: "one", 3: "three", 4: "four", 5: "five", 6: "six"}
    out = []
    for name in ("Gangnam B1", "Hyundai B1", "360Loc night", "4Seasons", "LaMAR", "Gangnam B2"):
        m = MAPS[name]
        numbers = [f"{m['map_images']:,}", rf"{m['points']/1e6:.2f}\,M"]
        if name.startswith(("Gangnam", "Hyundai")):
            again = name == "Gangnam B2" and all(m[k] == MAPS["Gangnam B1"][k] for k in ("map_image_size", "query_image_size", "map_cameras", "seconds_between_map_images", "seconds_between_queries"))
            when = "same day" if m["map_months"] == m["query_months"] else date(m["query_months"])
            out.append([name, f"{m['map_recordings']}, {date(m['map_months'])}", *numbers, f"{m['query_sequences']}, {when}, {words[m['query_phones']]} phones", f"{m['queries']:,}",
                        *(["As Gangnam B1"]*2 if again else [f"Map: {words[m['map_cameras']]} cameras, {size(m['map_image_size'][0])}. Query: {size(m['query_image_size'][0])}",
                                                             rf"Map: every {m['seconds_between_map_images']:.0f}\,s. Query: every {m['seconds_between_queries']:.0f}\,s"])])
        elif name == "360Loc night":
            assert m["map_recordings"] == m["scenes"]
            out.append([f"{name}, {m['scenes']} scenes", "1 per scene, daytime", *numbers, f"{m['query_sequences']}, night", f"{m['queries']:,}",
                        f"Map: five views, {size(m['map_image_size'][0])}. Query: two views, {size(m['query_image_size'][0])}", r"All released frames, 0.5\,m apart"])
        elif name == "4Seasons":
            assert m["map_recordings"] == m["scenes"] and m["map_image_size"] == m["query_image_size"]
            out.append([f"{name}, {m['scenes']} scenes", "1 per scene", *numbers, m["query_sequences"], f"{m['queries']:,}", f"Left camera, gray, undistorted, {size(m['map_image_size'][0])}", r"Every second keyframe, 0.2\,s and 1.9\,m apart"])
        else:
            out.append([f"{name}, {m['scenes']} scenes", f"{m['map_sessions']}", *numbers, f"{m['query_sessions']}", f"{m['queries']:,}",
                        f"Phones: {size(m['query_image_size'][1])}. HoloLens: four cameras, {size(m['query_image_size'][0])}", r"Selection of the benchmark. Query: about 1\,s apart"])
    return out


def accuracy():
    def row(label, key, scope="four datasets"):
        base, hpr, c, e = values(DATA["thresholds"][key], scope).T
        n = sequence("queries", scope)
        assert (hpr-base == c-e).all()
        return [label, f"{100*base.sum()/n.sum():.2f}", f"{100*hpr.sum()/n.sum():.2f}", f"{c.sum():,}", f"{e.sum():,}", interval(points(c-e, n), 2, True)]
    return ([row(s, "before refinement, 5 m", s) for s in FOUR]+[row(r"\textbf{Four datasets}", "before refinement, 5 m")]
            + [row(THRESHOLDS[t], "before refinement, "+t) for t in list(THRESHOLDS)[1:]]+[row(THRESHOLDS[t], "refined, "+t) for t in THRESHOLDS])


def candidate_poses():
    out = []
    out.append([r"\textbf{HPR}", "10.0", f"{correctable('four datasets')[1].sum():,}", *counts("HPR"), "--"])
    short = {"random subsets of 5, first": "Random subsets of five", "repeated PnP": "Repeated PnP"}
    for r in ("clusters of nearby cameras", "random subsets of 5, first", "repeated PnP", "blocks of 25", "blocks of 10", "blocks of 2", "single references"):
        v, d = rule(r, "four datasets")
        calls = calls_and_pairs(r, "four datasets")[0]
        out.append([short.get(r, NAMES[r]), f"{calls:.1f}", f"{values(RULES['with_correct_candidate'][r], 'four datasets').sum():,}",
                    f"{v[:, 0].sum():,}", f"{v[:, 1].sum():,}", gain(d.sum()), interval(total(net("HPR")-d))])
    return out


def selection_rules():
    names = {"image term alone": "Image term alone", "history term alone": "History term alone", "k/n": "Matched fraction $k/n$", "inliers of each PnP solution": "PnP inliers",
             "inliers with history term": "Inliers with history term", "Doppelgangers++": "Doppelgangers++", "majority vote of the block poses": "Majority vote of the block poses"}
    return [[label, *counts(name), minus(name)] for name, label in names.items()]


def image_term():
    return [[label, *counts(name), minus(name)] for name, label in {**{k: FORMS[k] for k in ("k/sqrt(n)", "k/sqrt(M)", "k", "o/d")}, "inliers counted on all matches": "Inliers counted on all matches"}.items()]


def top_images():
    out = []
    for scope in ("four datasets", "4Seasons", "without 4Seasons", "LaMAR"):
        hloc = np.column_stack([values(DATA["thresholds"][f"before refinement, {t}"], scope)[:, 0] for t in ("0.1 m", "0.25 m", "1 m", "5 m")])
        out.append(["HLoc, top 50", *(f"{x:,}" for x in hloc.sum(0))])
        for k in (5, 10, 25, 50):
            v = values(DATA["hloc_with_fewer_images"][f"top {k}: correct at 0.1 m, 0.25 m, 1 m, 5 m"], scope)
            out.append(["Top 50, no clusters" if k == 50 else f"Top {k}", *(interval(total(x), 0, True) for x in (v-hloc).T)])
    return out


def threshold_counts(t):
    """4Seasons at RANSAC threshold t, per sequence: failures of HLoc, those with a correct cluster pose, with a correct cluster or block pose, net gain of HPR and failures of HPR."""
    v = np.array(THRESHOLD["counts"][t])
    return v[:, 0]-v[:, 1], v[:, 4], v[:, 5], v[:, 2]-v[:, 3], v[:, 0]-v[:, 6]


def ransac_threshold():
    out = []
    # Section 5.1: the net gain stays significantly above the upper bound of the original candidates at every threshold
    assert all(total(g-cluster)[1] > 0 for _, cluster, _, g, _ in map(threshold_counts, THRESHOLD["counts"]))
    for t in THRESHOLD["counts"]:
        f, cluster, block, gain_, hpr = threshold_counts(t)
        share = lambda x: rf"{x.sum():,} ({100*x.sum()/f.sum():.1f}\%)"
        out.append([t, f"{f.sum():,}", share(cluster), share(block), interval(total(gain_)), f"{hpr.sum():,}"])
    return out


def seed_counts(s):
    """The four datasets with RANSAC seed s, per sequence: failures of HLoc, those with a correct cluster pose, and net gain of HPR."""
    v = np.array(SEEDS["counts"][s])
    return v[:, 0]-v[:, 1], v[:, 4], v[:, 2]-v[:, 3]


def few_landmarks():
    out = []
    for scope, label in (("four datasets", "Four datasets"), ("LaMAR", "LaMAR")):
        for i, (name, quantity) in enumerate((("k/n", "$k/n$"), ("landmark overlap", "Landmark overlap"))):
            _, new, n100, n500 = values(DATA["image_quantity_alone"][name], scope).sum(0)
            out.append(["" if i else label, quantity, new, n100, n500])
    return out


def sensitivity():
    out, parameters = [], DATA["parameters"]

    def row(name, r, g):
        return [r, g, *(interval(total(net(name, s))) for s in ("four datasets", "LaMAR")), *(interval(total(net(name, s, "five_seconds"))) for s in ("datasets with timestamps", "4Seasons", "both B1 datasets"))]
    for i, prefix in enumerate(("r=", "gamma=")):
        for name in sorted((n for n in parameters if n == "HPR" or n.startswith(prefix)), key=lambda n: parameters[n][i]):
            r, g = parameters[name]
            if name == "HPR":
                out.append(row(name, *((rf"\textbf{{{r:.3f}}}", f"{g:.2f}") if i == 0 else (f"{r:.3f}", rf"\textbf{{{g:.2f}}}"))))
            else:
                out.append(row(name, *((f"{r:.2f}", f"{g:.2f}") if i == 0 else (f"{r:.3f}", f"{g:.2f}"))))
    return out


def further():
    out = []
    for scope, label in [(s, s) for s in FURTHER]+[("other sequences", "All")]:
        n = sequence("queries", scope)
        c, e = values(DATA["corrected_and_new_failures"]["HPR"], scope).sum(0)
        out.append([label, len(n), f"{n.sum():,}", f"{n.sum()-sequence('hloc_correct', scope).sum():,}", c, e, "$0$" if c == e == 0 else interval(total(net("HPR", scope)))])
    return out


def cause(start, scope="four datasets"):
    """Counts per sequence of the entry of causes.json whose name begins with start."""
    return values(next(v for k, v in CAUSES.items() if k.startswith(start)), scope)


def median(counts, scale=1):
    """Median of values that are given as numbers of failures by value."""
    return np.median(np.repeat([int(v) for v in counts], list(counts.values())))/scale


def groups():
    """The three groups of failures: medians of the clusters and of the inliers of the ground-truth pose."""
    g = [CAUSES["number of failures by value, four datasets"][k] for k in ("original candidate", "only a block pose", "none")]
    total_ = [sum(x["cluster poses"].values()) for x in g]
    few = [100*sum(n for v, n in x["matches that fit the true pose"].items() if int(v) < 4)/t for x, t in zip(g, total_)]
    row = lambda label, name, scale=1: [label, *(f"{median(x[name], scale):.0f}" for x in g)]
    return [["Failures", *(f"{t:,}" for t in total_)], row("Largest cluster, percentage of the 50 images", "images in the largest cluster", 0.5), row("Largest cluster, diameter (m)", "diameter of the largest cluster, meters, rounded"),
            row("Cluster poses", "cluster poses"), row("Inliers of the fitted ground-truth pose", "matches that fit the true pose"), [r"Failures with fewer than four such inliers (\%)", *(f"{x:.0f}" for x in few)]]


def causes():
    """Failures for which only a block pose is correct, by case and dataset, and how many of them two other searches solve."""
    v = {s: cause("only a block pose is correct, by case", s).sum(0) for s in (*FOUR, "four datasets")}
    row = lambda label, cases: [label, *(f"{v[s][cases, 0].sum()}" for s in v), *(f"{v['four datasets'][cases, i].sum()}" for i in (1, 2))]
    return [row("More inliers for the correct pose", [0]), row("Shared matches, inaccurate pose", [1]), row("Other matches", [2, 3]), row(r"\quad cluster pose over $20\,\mathrm{m}$ off", [2]),
            row(r"\quad cluster pose within $20\,\mathrm{m}$", [3]), row("All", [0, 1, 2, 3])]


INLIERS = "inliers with history term"


def text():
    """Numbers of the text that no table shows, on the four datasets unless named otherwise."""
    n, base = sequence("queries", "four datasets"), sequence("hloc_correct", "four datasets")
    show = lambda t, digits=0: "{:,.{d}f} [{:,.{d}f}, {:,.{d}f}]".format(*t, d=digits)
    cells = [net(k) for k in ("HPR", "cluster poses, HPR outputs", "block poses, HLoc outputs", "cluster poses, HLoc outputs")]
    small = [net(k, "without 4Seasons") for k in ("HPR", "cluster poses, HPR outputs", "block poses, HLoc outputs")]
    hloc20, hpr20, up, _ = values(TEXT["position error above 20 m"]["HLoc, HPR, only HPR, only HPR where HLoc is correct"], "four datasets").T
    missing = values(TEXT["no correct candidate"]["HPR failures"], "four datasets").sum()
    alone = [(lambda v: v[:, 0]-v[:, 1])(values(DATA["image_quantity_alone"][k], "four datasets")) for k in ("landmark overlap", "k/n")]
    fine = [(lambda v: v[:, 1]-v[:, 0])(values(DATA["thresholds"][w+", 0.1 m"], "LaMAR")) for w in ("before refinement", "refined")]
    refined = lambda scope, t, when="refined": (lambda v: v[:, 1]-v[:, 0])(values(DATA["thresholds"][f"{when}, {t}"], scope))
    recall = 100*values(DATA["thresholds"]["refined, 0.1 m"], "four datasets").sum(0)[:2]/n.sum()
    size = {s: (sequence("queries", s).sum(), failures(s).sum()) for s in SCOPES}
    cluster, block = (x.sum() for x in correctable("four datasets"))
    mutual = lambda s: total(block_effect(s)[2]-block_effect(s)[1])
    refined_rule = lambda name, s: values(DATA["after_refinement"][name], s)
    after = {k: refined_rule(k, "four datasets") for k in DATA["after_refinement"]}
    refined_gain = lambda name, s: (lambda v: v[:, 0]-v[:, 1])(refined_rule(name, s))
    minus_rule = lambda s: [refined_gain("HPR", s)-refined_gain(INLIERS, s), *(refined_rule("HPR", s)-refined_rule(INLIERS, s)).T[1:3]]     # net gain, new failures, errors above 20 m
    only = lambda s: values(next(iter(TEXT["failures with a correct pose only from a block"].values())), s).sum(0)
    correctable_only, corrected_only, _, wide_cluster = only("four datasets")
    assert correctable_only == block-cluster
    wider = lambda s: " and ".join(show(total((lambda v: v[:, 3]-v[:, 4]-v[:, 1])(values(v, s)))) for v in TEXT["wider thresholds"].values())
    refined_limit = lambda s: values(next(iter(TEXT["limit after the refinement"].values())), s)
    searches, whole = cause("only a block pose is correct, by case").sum((0, 1)), cause("one cluster holds all").sum(0)
    extra, steps = cause("no candidate is correct").sum(), cause("only a block pose is correct, and any").sum(0)
    several = cause("failures with at least two cluster poses").sum(0)
    by_value, shared_ = CAUSES["number of failures by value, four datasets"], CAUSES["number of failures with shared matches by value, four datasets"]
    none_ = by_value["none"]
    cases = cause("only a block pose is correct, by case").sum(0)[:, 0]     # the text says that other matches make up about half of these failures and shared matches most of the others
    assert 0.45 < cases[2:].sum()/cases.sum() < 0.55 and cases[1] > 0.5*cases[:2].sum()
    assert searches[0] == correctable_only and whole[0] == 0 and steps.sum(0).tolist() == [correctable_only, block]
    shared = values(next(iter(TEXT["LaMAR sessions of recordings that also provide map images"].values())), "LaMAR") == 1
    adding = [k for k in NAMES if k not in ("no block poses", "blocks of 5 without other cluster poses")]
    quantity = lambda q, k, s: (lambda v: v[:, 0]-v[:, 1])(values(RULES["fitted_parameters"][k] if q == "HPR" else RULES["other_image_quantities"][f"{q}, {k}"], s))
    combinations = lambda s: sum(total(d)[1] > 0 for q in ("HPR", "k/n", "o/d") for k in adding for d in [quantity(q, k, s)-quantity(q, "no block poses", s)])
    assert len(adding) == 10
    other = {v.sum(): v for k, x in TEXT["HMM with other settings"].items() if not k.endswith("k/n, as in the paper: C, E") or "elapsed" in k for v in [np.subtract(*values(x, "four datasets").T)]}
    near = values(next(iter(TEXT["without HLoc errors above 10 km"].values())), "four datasets")
    pixels = values(next(iter(TEXT["other pixel limits of the refinement"].values())), "four datasets")
    moved = values(next(iter(TEXT["position errors of HLoc above 20 m with HPR"].values())), "four datasets").sum(0)
    assert moved[:3].sum() == hloc20.sum() and moved[3] == up.sum()
    for s in ("four datasets", "LaMAR"):     # failures of the refined HLoc
        assert (refined_limit(s)[:, 0] == sequence("queries", s)-values(DATA["thresholds"]["refined, 5 m"], s)[:, 0]).all()
    farm = np.array([s["sequence"].startswith("Boreas-RT farm") for s in DATA["sequences"] if s["dataset"] in FURTHER])
    ce = lambda name: values(DATA["corrected_and_new_failures"][name], "four datasets").sum(0)
    limits = {k: np.subtract(*np.array(LIMITS["blocks of 5"][k]).T) for k in ("1", "7", "10")}
    two, ten = (values(TEXT["series of failures"][f"at least {k}: HLoc, HPR"], "four datasets") for k in (2, 10))
    seen, none, blocks, major, subsets5, major5 = values(next(iter(TEXT["majority of references from the true place"].values())), "four datasets").sum(0)
    without = [(lambda v: v[:, 0]-v[:, 1])(values(v, "four datasets")).sum() for v in TEXT["parameters fitted without one sequence of Gangnam B2"].values()]
    samples = [x[2] for x in TEXT["parameters fitted on 200 bootstrap samples of Gangnam B2"]["r, gamma, net gain on the four datasets"]]
    other_seeds = [seed_counts(s) for s in SEEDS["counts"] if s != "0"]
    lamar20 = values(TEXT["position error above 20 m"]["LaMAR: HPR, random subsets of 5, second"], "LaMAR")
    return {"Failures of HLoc and HPR": f"{(n-base).sum():,} and {(n-base-cells[0]).sum():,}, reduction in percent {show(reduction(n-base, n-base-cells[0]), 1)}",
            "Net gain without 4Seasons": show(total(small[0])), "Net gain on LaMAR": show(total(net("HPR", "LaMAR"))),
            "Failures of HLoc on LaMAR, reduction in percent": f"{failures('LaMAR').sum()}, {show(reduction(failures('LaMAR'), failures('LaMAR')-net('HPR', 'LaMAR')), 1)}",
            "Points below HLoc at 0.1 m before the refinement": f"{-points(refined('four datasets', '0.1 m', 'before refinement'), n)[0]:.2f}",
            "Net gain of the landmark overlap and of k/n, both alone": f"{alone[0].sum()} and {alone[1].sum()}",
            "Position errors above 20 m with HLoc and HPR": f"{hloc20.sum():,} and {hpr20.sum():,}, reduction in percent {show(reduction(hloc20, hpr20), 1)}",
            "Largest loss in net gain with another form of the image term": f"{max((net('HPR')-net(k)).sum() for k in ('k/n', 'k/sqrt(n)', 'k/sqrt(M)', 'k', 'o/d')):.0f} queries",
            "Series of at least two consecutive failures, HLoc and HPR": f"{two[:, 0].sum()} and {two[:, 1].sum()}, difference {show(total(two[:, 0]-two[:, 1]))}; of at least ten: {ten[:, 0].sum()} and {ten[:, 1].sum()}",
            "New failures when poses are ranked by the landmark overlap or k/n alone": "{} and {}".format(*(values(DATA["image_quantity_alone"][k], "four datasets").sum(0)[1] for k in ("landmark overlap", "k/n"))),
            "Net gain with k/n in place of the landmark overlap and of HPR": f"{net('k/n').sum()} and {net('HPR').sum()}",
            "The rule (PnP inliers + 1)/d, net gain": f"{net(INLIERS).sum()}",
            "Queries and sequences of 360Loc night": f"{size['360Loc night'][0]:,} and {len(sequence('queries', '360Loc night'))}",
            "Previous HPR instead of HLoc outputs with the block poses, four datasets and LaMAR": " and ".join(show(total(net("HPR", s)-net("block poses, HLoc outputs", s))) for s in ("four datasets", "LaMAR")),
            **{f"Refined HPR minus this upper bound, {s}": show(total(refined_lead(s))) for s in ("four datasets", "without 4Seasons", "LaMAR")},
            "LaMAR, sequences captured together with map images, all sequences": f"{shared.sum()} and {len(shared)}", "Their images": f"{sequence('queries', 'LaMAR')[shared].sum()}",
            "Net gain of the HMM with other settings, smallest and largest, and HPR minus the best": "{} and {}, {}".format(min(other), max(other), show(total(net("HPR")-other[max(other)]))),
            **{f"Effect of the block poses with previous HPR outputs minus that with the image term alone, {s}": show(total(block_effect(s)[2]-block_effect(s)[0])) for s in ("four datasets", "without 4Seasons", "360Loc night", "LaMAR")},
            **{f"Sequences, and units when they are resampled jointly, {s}": "{} and {}".format(*(len(x) for x in (sequence("queries", s), by_recording(sequence("queries", s), s)))) for s in ("four datasets", "LaMAR")},
            "Only a block pose is correct, a longer search finds a correct pose, all, percent": f"{searches[1]}, {searches[0]}, {100*searches[1]/searches[0]:.0f}",
            "Repeated PnP, only a block pose is correct, percent, the others": f"{searches[2]}, {searches[0]}, {100*searches[2]/searches[0]:.0f}, {searches[0]-searches[2]}",
            "Repeated PnP, no candidate is correct": f"{extra} of the {sum(none_['cluster poses'].values()):,}", "Correct candidate from repeated PnP, together": f"{extra+searches[2]+cluster}",
            "One cluster holds all 50 images, only a block pose is correct": f"{whole[1]} of the {searches[0]}",
            "Medians with shared matches, position error of the cluster pose and of the block pose": f"{median(shared_['position error of the cluster pose, tenths of a meter'], 10):.1f} and {median(shared_['of the block pose, tenths of a meter'], 10):.1f}",
            "Median distance of the landmarks": f"{median(shared_['median distance of the matched landmarks, tenths of a meter'], 10):.0f}",
            "Median inliers of the ground-truth pose, no candidate correct, only a block pose correct": f"{median(none_['matches that fit the true pose']):.0f} and {median(by_value['only a block pose']['matches that fit the true pose']):.0f}",
            "Failures with at least two cluster poses, only a block pose is correct, lowest and highest group of the largest cluster": "{} of {}, {} of {}".format(*several[0], *several[4]),
            "Failures that need a block pose, lowest and highest group of the largest cluster, percent": "{:.0f} and {:.0f}".format(*(100*steps[i, 0]/steps[i, 1] for i in (0, 4))),
            "Net gain with parameters fitted without one sequence of B2, smallest and largest": f"{min(without)} and {max(without)}",
            "Net gain with parameters fitted on 200 bootstrap samples of B2, smallest and largest": f"{min(samples)} and {max(samples)}",
            "HPR failures, those without a correct candidate, their percentage and the rest": f"{(n-base-cells[0]).sum():,}, {missing:,}, {100*missing/(n-base-cells[0]).sum():.1f}, {(n-base-cells[0]).sum()-missing}",
            "Queries and sequences": f"{n.sum():,} and {len(n)}",
            "Queries of 4Seasons and of all four datasets": f"{size['4Seasons'][0]:,} and {n.sum():,}",
            **{f"Queries and failures, {k}": f"{v[0]:,} and {v[1]:,}" for k, v in size.items() if k in ("four datasets", "without 4Seasons", "LaMAR", "other sequences")},
            "Queries and sequences of LaMAR": f"{size['LaMAR'][0]:,} and {len(sequence('queries', 'LaMAR'))}",
            "Queries of both B1 datasets": f"{size['both B1 datasets'][0]:,}",
            "Failures with a correct cluster pose, with a correct cluster or block pose, all": f"{cluster:,}, {block:,}, {size['four datasets'][1]:,}",
            **{f"HPR minus the upper bound of the original candidates, {s}": show(total(net("HPR", s)-correctable(s)[0])) for s in ("four datasets", "without 4Seasons", "both B1 datasets")},
            "Failures that get a correct candidate only from the block poses, both B1 datasets": f"{np.subtract(*correctable('both B1 datasets')[::-1]).sum()}",
            "Effect of the block poses with the image term alone and with previous HPR outputs": f"{show(total(block_effect('four datasets')[0]))} and {show(total(block_effect('four datasets')[2]))}",
            "Upper bound of the original candidates in full percent of the failures": f"{100*cluster/size['four datasets'][1]:.0f}", "The same with the block poses": f"{100*block/size['four datasets'][1]:.0f}",
            "Reduction of the failures on LaMAR in full percent": f"{reduction(failures('LaMAR'), failures('LaMAR')-net('HPR', 'LaMAR'))[0]:.0f}",
            "Reduction of the failures with its interval in full percent": "{:.0f}, {:.0f}, {:.0f}".format(*reduction(n-base, n-base-cells[0])),
            "Failures with a correct pose only from a block, corrected ones, their fraction of all corrected failures in thirds": f"{correctable_only}, {corrected_only}, {3*corrected_only/ce('HPR')[0]:.0f}, {ce('HPR')[0]:,}",
            "Of all with a wide cluster": f"{wide_cluster} and {correctable_only}",
            **{f"HPR minus the upper bound of the original candidates at 10 m and 20 m, {s}": wider(s) for s in ("four datasets",)},
            "Upper bound of the original candidates at 10 m and 20 m in full percent of the failures": " and ".join(f"{100*v[:, 1].sum()/v[:, 0].sum():.0f}" for v in (values(x, "four datasets") for x in TEXT["wider thresholds"].values())),
            "Sequences with more correct poses, and all": f"{(net('HPR', 'four datasets') > 0).sum()} and {len(n)}",
            "Failures with a correct candidate from repeated PnP": f"{values(RULES['with_correct_candidate']['repeated PnP'], 'four datasets').sum():,}",
            "Landmark overlap alone, corrected and new failures and net gain": f"{ce('image term alone')[0]}, {ce('image term alone')[1]}, {np.subtract(*ce('image term alone'))}",
            "Net gain of the landmark overlap alone and of HPR": f"{np.subtract(*ce('image term alone'))} and {cells[0].sum()}",
            "Recall in percent with both methods refined at 0.1 m and 1 degree, HPR and HLoc": f"{recall[1]:.2f} and {recall[0]:.2f}",
            "Gain of the block poses with parameters fitted again on both B1 datasets": show(total(net("HPR", "both B1 datasets")-rule("no block poses", "both B1 datasets")[1])),
            "HPR minus k/n on the datasets with timestamps at five seconds": show(total(net("HPR", "datasets with timestamps", "five_seconds")-net("k/n", "datasets with timestamps", "five_seconds"))),
            "Net gain with one block": f"{limits['1'].sum()}", "Net gain with ten blocks minus seven": show(total(limits["10"]-limits["7"])),
            "Failures with a correct original candidate, 4Seasons and 360Loc, percent": "{:.0f} and {:.0f}".format(*(100*correctable(s)[0].sum()/failures(s).sum() for s in ("4Seasons", "360Loc night"))),
            "Upper bound with single references, and their PnP calls relative to blocks of five": f"{values(RULES['with_correct_candidate']['single references'], 'four datasets').sum():,}, {calls_and_pairs('single references', 'four datasets')[0]/calls_and_pairs('blocks of 5', 'four datasets')[0]:.0f}",
            "PnP calls with blocks of two relative to blocks of five": f"{calls_and_pairs('blocks of 2', 'four datasets')[0]/calls_and_pairs('blocks of 5', 'four datasets')[0]:.1f}",
            "Failures of HLoc on 4Seasons at a RANSAC threshold of 12 pixels and at the tighter threshold with the fewest": f"{threshold_counts('12')[0].sum():,} and {min(threshold_counts(t)[0].sum() for t in THRESHOLD['counts'] if t != '12'):,}",
            "Net gain of HPR on 4Seasons at that threshold": show(total(threshold_counts(min((t for t in THRESHOLD["counts"] if t != "12"), key=lambda t: threshold_counts(t)[0].sum()))[3])),
            "Upper bound of the original candidates on 4Seasons in full percent of the failures, smallest and largest over the thresholds": "{:.0f} and {:.0f}".format(*(f(100*threshold_counts(t)[1].sum()/threshold_counts(t)[0].sum() for t in THRESHOLD["counts"]) for f in (min, max))),
            "Upper bound with the block poses on 4Seasons in full percent of the failures, smallest and largest over the thresholds": "{:.0f} and {:.0f}".format(*(f(100*threshold_counts(t)[2].sum()/threshold_counts(t)[0].sum() for t in THRESHOLD["counts"]) for f in (min, max))),
            "Other random seeds with a net gain significantly above the upper bound of the original candidates; this bound in full percent of the failures, smallest and largest; net gain, smallest and largest":
                "{}; {:.0f} and {:.0f}; {} and {}".format(sum(total(g-c)[1] > 0 for _, c, g in other_seeds), *(f(100*c.sum()/x.sum() for x, c, _ in other_seeds) for f in (min, max)), *(f(g.sum() for *_, g in other_seeds) for f in (min, max))),
            "Other sequences without the Farm route of Boreas-RT": show(total(net("HPR", "other sequences")[~farm])),
            "Other sequences at 0.25 m, refined": show(total(refined("other sequences", "0.25 m"))),
            "Other sequences at 0.1 m before the refinement, fewer correct poses": show(total(-refined("other sequences", "0.1 m", "before refinement")))}


def tables():
    return {"availability": availability(), "accuracy": accuracy(), "controls": candidate_poses(), "scores": selection_rules(), "limit": limit(), "history": candidates_and_history(), "recordings": recordings(), "data": maps(), "groups": groups(), "causes": causes(), "topimages": top_images(), "threshold": ransac_threshold(), "forms": image_term(),
            "smalln": few_landmarks(), "sensitivity": sensitivity(), "further": further()}


if __name__ == "__main__":
    assert [s["sequence"] for s in DATA["sequences"]] == RULES["sequences"]
    assert (rule("blocks of 5", "four datasets")[0] == values(DATA["corrected_and_new_failures"]["HPR"], "four datasets")).all()
    assert (seed_counts("0")[2] == net("HPR")).all() and (seed_counts("0")[1] == correctable("four datasets")[0]).all()
    run(tables(), text())
