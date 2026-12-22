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
    # Dimensions in points, sized for one PVLDB column. Bar lengths are
    # proportional to the counts. The rank cells mark the top-three cutoff.
    start, stop = 65, 239
    shared = totals["shared"]
    cut = start+(stop-start)*shared/totals["full"]
    out = [
        r"% Generated by opening.py from the compact log and supplement/witness.json.",
        r"\begin{tikzpicture}[x=1pt,y=1pt,font=\footnotesize,inner sep=0pt]",
        r"\definecolor{hitink}{RGB}{26,57,84}",
        r"\definecolor{hitamber}{RGB}{152,62,20}",
        r"\definecolor{hitteal}{RGB}{0,99,91}",
        r"\node[anchor=west,font=\small\bfseries] at (0,114) {(a) One query with votes for $X$ and $Y$};",
        r"\draw[hitink!60,line width=.48pt] (0,105)--(239,105);",
        r"\node[anchor=west] at (1,98) {Replay};",
        r"\node at (89,98) {Prior $X$ votes used};",
        r"\node at (141,98) {Rank of $X$};",
        r"\node at (183,98) {Rank of $Y$};",
        r"\node at (223,98) {Hits};",
        r"\draw[hitink!40,line width=.35pt] (0,91)--(239,91);"]
    for which, label, color, y in (("full", "Full history", "hitamber", 83),
                                    ("visible", "Accept-all", "hitteal", 68)):
        out += [
            rf"\node[anchor=west] at (1,{y}) {{{label}}};",
            rf"\node at (89,{y}) {{{final[which+'_prior_X']}}};",
            rf"\node at (223,{y}) {{{final[which+'_hits']} / 2}};"]
        for f, x in (("X", 141), ("Y", 183)):
            rank = final[which+"_rank_"+f]
            if rank <= 3:
                out.append(rf"\filldraw[fill={color}!14,draw={color},line width=.52pt] "
                           rf"({x-17},{y-6}) rectangle ({x+17},{y+6});")
                out.append(rf"\node[text={color},font=\footnotesize\bfseries] at ({x},{y}) {{{rank} (hit)}};")
            else:
                out.append(rf"\node at ({x},{y}) {{{rank}}};")
    out += [
        r"\draw[hitink!60,line width=.48pt] (0,60)--(239,60);",
        rf"\node[anchor=west,font=\small\bfseries] at (0,47) {{(b) Matching the total of {totals['full']:,} hits}};"]
    for y, label, color, k in ((33, "Full history", "hitamber", "full_only"),
                                 (15, "With hindsight", "hitteal", "closed_only")):
        change = "lost" if k == "full_only" else "new"
        out += [
            rf"\node[anchor=west] at (1,{y}) {{{label}}};",
            rf"\filldraw[fill=hitink!9,draw=hitink!80,line width=.5pt] "
            rf"({start},{y-7}) rectangle ({cut:.5f},{y+7});",
            rf"\node[text=hitink,font=\footnotesize\bfseries] at ({(start+cut)/2:.5f},{y}) {{{shared:,} shared}};",
            rf"\filldraw[fill={color}!17,draw={color},line width=.65pt] "
            rf"({cut:.5f},{y-7}) rectangle ({stop},{y+7});",
            rf"\node[text={color},font=\footnotesize\bfseries] at ({(cut+stop)/2:.5f},{y}) {{{totals[k]:,} {change}}};"]
    out += [r"\end{tikzpicture}"]
    return "\n".join(out)+"\n"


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
