"""Bootstrap intervals, number formats and the output of the tables. Used by every tables.py."""
import re

import numpy as np

from layout import LAYOUT

DRAWS = 2000


def resample(rows):
    """Sums over 2,000 bootstrap samples of complete sequences. The first axis of rows holds the sequences, in the order of the files."""
    rows = np.asarray(rows, float)
    return rows[np.random.default_rng(0).integers(0, len(rows), size=(DRAWS, len(rows)))].sum(1)


def total(values):
    """Sum over the sequences with a paired 95% confidence interval."""
    return np.sum(values), *np.percentile(resample(values), [2.5, 97.5])


def points(values, queries):
    """The same in percentage points of the queries."""
    b = resample(np.column_stack((values, queries)))
    return 100*np.sum(values)/np.sum(queries), *np.percentile(100*b[:, 0]/b[:, 1], [2.5, 97.5])


def reduction(before, after):
    """Relative reduction of a count in percent."""
    b = resample(np.column_stack((before, after)))
    return 100*(1-np.sum(after)/np.sum(before)), *np.percentile(100*(1-b[:, 1]/b[:, 0]), [2.5, 97.5])


def number(x, digits=0, sign=False):
    """Number in LaTeX form. readable() turns it into plain text."""
    text = f"{abs(x):,.{digits}f}"
    zero = float(text.replace(",", "")) == 0
    return ("" if zero else "-" if x < 0 else "+" if sign else "")+text.replace(",", "{,}")


def interval(t, digits=0, sign=False):
    return f"${number(t[0], digits, sign)}\\ [{number(t[1], digits)},{number(t[2], digits)}]$"


def signed(x):
    return f"${number(x, 0, True)}$"


def gain(x):
    """Net gain in LaTeX form."""
    return f"{x:,.0f}" if x >= 0 else f"${number(x)}$"

def readable(cell):
    """A table cell as plain text."""
    x = re.sub(r"\\sqrt\{(\w+)\}", r"sqrt(\1)", str(cell))
    x = re.sub(r"\[.*\]", lambda m: re.sub(r"(?<!\{),(?!\})", ", ", m[0]), x)     # space between the bounds of an interval
    x = re.sub(r"\\ref\{(?:tab:)?(\w+)\}", lambda m: LAYOUT[m[1]][0].split(".")[0], x)
    for a, b in ((r"\quad ", "of these: "), (r"\%", "%"), (r"\times", " x "), (r"\gamma", "gamma"), ("{,}", ","), (r"\ ", " "), (r"\,", " "), (r"^\circ", " deg"), (r"^\ast", "*"), (r"\textbf", ""), (r"\mathrm", ""), ("--", "-"), ("$", ""), ("{", ""), ("}", "")):
        x = x.replace(a, b)
    return x


def show(title, header, groups):
    """Print a table with aligned columns. groups lists a heading, column names or None, and the rows."""
    groups = [(name, names or header, [[readable(c) for c in r] for r in rows]) for name, names, rows in groups]
    assert all(len(r) == len(names) for _, names, rows in groups for r in rows)
    print(title)
    earlier = None
    for name, names, rows in groups:
        width = [max(len(r[i]) for r in [names, *rows]) for i in range(len(names))]
        line = lambda r: "  "+"  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, width))).rstrip()
        if name:
            print(f" {name}")
        if names != earlier or name:
            print(line(names))
        earlier = names
        print(*map(line, rows), "", sep="\n")


def run(tables, text):
    """Print all tables, and the numbers that only the text of the paper gives."""
    for name in sorted(tables, key=list(LAYOUT).index):
        rows = tables[name]
        title, header, groups = LAYOUT[name]
        assert not groups or sum(n for _, n, _ in groups) == len(rows)
        cut, start = [], 0
        for group, n, names in groups or [("", len(rows), None)]:
            cut.append((group, names, rows[start:start+n]))
            start += n
        show(title, header, cut)
    print("Numbers in the text")
    for name, value in text.items():
        print(f"  {name}: {value}")
