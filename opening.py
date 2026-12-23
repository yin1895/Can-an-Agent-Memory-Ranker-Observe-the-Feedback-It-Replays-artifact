"""Rebuild Figure 1 from the fixed numeric replay and the equal-score witness.

Run from the package root. Requires Python 3.11, standard library only.
The two panels compare different histories. The first uses accept-all
on one real repository. The second uses the closest pooled score match.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from verify import ranking, read
from supplement.overlap import replay


REPO, X, Y = 10000442, 10002871, 10003845


def positive(it):
    return sum(v["sign"] == 1 for v in it["votes"])


def trace(group):
    """Audit all eight sessions in order. Reconstruct the visible and full paths.

    The extra reconstruction admits exactly one external unit, on the
    first panel. It must reproduce all sets, even the unscored ones.
    """
    prior = {"full": [], "visible": [], "one": []}
    result = []
    for number, s in enumerate(group, 1):
        start, end = s["start"], s["finish"]
        keys = [it["fact"] for it in s["items"]]
        votes = {it["fact"]: positive(it) for it in s["items"]}
        ranks = dict(zip(keys, ranking(s)))
        row = dict(repo=REPO, panel=number, sid=s["sid"], start=start, finish=end,
                   n=len(keys), scored=int(len(keys) >= 5), base_X=ranks[X]+1,
                   X_votes=votes[X], Y_votes=votes.get(Y, ""), base_Y=ranks[Y]+1 if Y in keys else "")
        sets = {}
        for name, history in prior.items():
            counts = Counter(k for time, k in history if time < start)
            order = sorted(keys, key=lambda k: (-counts[k], ranks[k]))
            top = set(order[:3])
            sets[name] = top
            row[name+"_prior_X"] = counts[X]
            row[name+"_rank_X"] = order.index(X)+1
            row[name+"_rank_Y"] = order.index(Y)+1 if Y in keys else ""
            row[name+"_top3"] = " ".join(str(k) for k in order[:3])
            row[name+"_hits"] = sum(votes[k] for k in top) if row["scored"] else ""
            for k, n in votes.items():
                if end is not None and (name == "full" or k in top or (name == "one" and number == 1 and k == X)):
                    history.extend([(end, k)]*n)
        assert sets["one"] == sets["full"]
        result.append(row)
    assert len(result) == 8
    assert all(r["n"] == 4 and r["base_X"] == r["visible_rank_X"] == 4 for r in result[:7])
    assert all(r["base_Y"] == "" and r["finish"] < result[-1]["start"] for r in result[:7])
    assert [r["X_votes"] for r in result[:7]] == [1, 0, 1, 1, 0, 1, 1]
    assert [r["full_rank_X"] for r in result[:7]] == [4, 4, 1, 1, 1, 1, 1]
    assert result[1]["start"] < result[0]["finish"] < result[2]["start"]
    f = result[-1]
    assert (f["sid"], f["n"], f["X_votes"], f["Y_votes"]) == (10006340, 6, 1, 1)
    assert sum(positive(it) for it in group[-1]["items"]) == 2
    assert (f["full_prior_X"], f["visible_prior_X"]) == (5, 0)
    assert (f["full_rank_X"], f["full_rank_Y"]) == (1, 4)
    assert (f["visible_rank_X"], f["visible_rank_Y"]) == (6, 3)
    assert f["full_hits"] == f["visible_hits"] == 1
    return result


def audit(root):
    """Compare vote identities directly, preserving multiple positive votes."""
    cert = json.loads((root/"supplement/witness.json").read_text(encoding="utf8"))
    plans = {(p, r): (h, i, [tuple(x) for x in t]) for p, r, h, i, t in cert["witness"]}
    assert len(plans) == len(cert["witness"]) == 277
    case, rows, seen = None, [], set()
    for p in "ABCD":
        groups = defaultdict(list)
        for s in read(root/"compact"/(p+".json.gz"))["slates"]:
            groups[s["repo"]].append(s)
        if p == "A":
            case = trace(groups[REPO])
        assert seen.isdisjoint(groups)
        seen.update(groups)
        for r, g in sorted(groups.items()):
            n = sum(positive(it) for s in g if s["n"] >= 5 for it in s["items"])
            if not n:
                continue
            h, i, plan = plans.pop((p, r))
            ref = replay(g)
            alt = replay(g, plan)
            assert (len(alt), len(alt & ref)) == (h, i)
            rows.append(dict(sample=p, repository=r, scored_votes=n, full=len(ref),
                             closest=h, shared=i, full_only=len(ref-alt), closed_only=len(alt-ref)))
    assert case and not plans
    totals = {k: sum(row[k] for row in rows) for k in list(rows[0])[2:]}
    assert totals == dict(scored_votes=2282, full=1438, closest=1438, shared=1195,
                          full_only=243, closed_only=243)
    assert totals["closest"]+totals["shared"] == cert["upper_bounds"]["H+I"]
    assert totals["full_only"] == cert["minimum_replacements"]
    # The upper bound itself is recomputed by supplement/overlap.py.
    return case, rows, totals


def chart(final, totals):
    """First draw ranks on one common scale, then partition the union of hits."""
    shared, old, new = (totals[key] for key in ("shared", "full_only", "closed_only"))
    assert old + shared == totals["full"] == totals["closest"] == shared + new
    unit = 238 / (old + shared + new)
    start, stop = 1 + old * unit, 239 - new * unit

    def pos(which, fact):
        rank = final[which + "_rank_" + fact]
        assert 1 <= rank <= 6
        return 69 + 23 * (rank - 1)

    lines = [r"""% Generated by opening.py from the compact log and supplement/witness.json.
\input{figstyle}
\begin{document}
\begin{tikzpicture}[chart]
\path[use as bounding box] (0,0) rectangle (240,144);
\node[heading,anchor=west] at (0,138) {(a) One query};
\node[font=\charttext\bfseries] at (92,138) {Top three};
\node[font=\charttext\bfseries,text=slate] at (161,138) {Omitted};
\node[font=\charttext\bfseries] at (221,138) {Hits};
\fill[mist] (57.5,75) rectangle (126.5,130);
\draw[slate,dash pattern=on 2pt off 1.6pt,line width=.55pt] (126.5,75)--(126.5,130);
\foreach \r in {1,...,6}{
  \node[tick] at (46+23*\r,124) {\r};
  \foreach \y in {108,85}
    \fill[slate!48] (46+23*\r,\y) circle[radius=1.05pt];}"""]
    for which, label, y in (("full", "Full history", 108), ("visible", "Accept-all", 85)):
        lines.extend([
            rf"\node[anchor=west] at (1,{y+4}) {{{label}}};",
            rf"\node[anchor=west,tick] at (1,{y-5}) {{{final[which+'_prior_X']} \textit{{X}} votes used}};",
            rf"\node[font=\charttext\bfseries] at (221,{y}) {{{final[which+'_hits']} of 2}};"])
    for fact, color in (("Y", "sea"), ("X", "rust")):
        stroke = "solid" if fact == "Y" else r"dash pattern=on 3pt off 2pt,preaction={draw=white,line width=3.4pt}"
        lines.append(rf"\draw[{color},line width=1.1pt,{stroke}] "
                     rf"({pos('full',fact)},108)--({pos('visible',fact)},85);")
        for which, y in (("full", 108), ("visible", 85)):
            fill = rf"fill={color},text=white" if final[which+"_rank_"+fact] <= 3 else rf"draw={color},fill=white,text={color}"
            lines.append(rf"\node[dot,{fill},line width=.8pt] at ({pos(which,fact)},{y}) {{{fact}}};")

    lines += [
        r"\draw[hair,line width=.5pt] (0,69)--(240,69);",
        r"\node[heading,anchor=west] at (0,60) {(b) All 277 scored repositories};",
        rf"\draw[ink,line width=.55pt] (1,36)--(1,40)--({stop:.4f},40)--({stop:.4f},36);",
        rf"\node at ({(1+stop)/2:.4f},47) {{Full history \enspace\textbf{{{totals['full']:,} hits}}}};",
        rf"\fill[rust] (1,17) rectangle ({start:.4f},33);",
        rf"\fill[mist] ({start:.4f},17) rectangle ({stop:.4f},33);",
        rf"\fill[sea] ({stop:.4f},17) rectangle (239,33);",
        rf"\node[text=white,font=\ticktext\bfseries] at ({(1+start)/2:.4f},25) {{{old} lost}};",
        rf"\node[font=\charttext\bfseries] at ({(start+stop)/2:.4f},25) {{{shared:,} shared}};",
        rf"\node[text=white,font=\ticktext\bfseries] at ({(239+stop)/2:.4f},25) {{{new} new}};",
        rf"\draw[ink,line width=.55pt] ({start:.4f},14)--({start:.4f},10)--(239,10)--(239,14);",
        rf"\node at ({(start+239)/2:.4f},3.4) {{Best match with hindsight \enspace\textbf{{{totals['closest']:,} hits}}}};",
        r"\end{tikzpicture}", r"\end{document}"]
    return "\n".join(lines)+"\n"


def save(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="Write all three derived files here")
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    panels, pairs, totals = audit(here)
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out/"opening.csv", panels)
    save(args.out/"overlap.csv", pairs)
    (args.out/"opening.tex").write_text(chart(panels[-1], totals), encoding="utf8", newline="\n")
    print("Figure 1", len(panels), "panels in the example,", len(pairs), "repositories", totals)
