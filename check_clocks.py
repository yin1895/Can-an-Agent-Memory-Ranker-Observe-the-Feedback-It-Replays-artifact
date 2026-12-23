"""Check the all-clock implication by exhaustive tiny replays with delayed votes."""
from itertools import product
from random import Random
from audit_controls import robust


def check():
    rng=Random(236)
    total=blocked=0
    for example in range(180):
        rows=[]
        keys=list(range(6))
        for start in [0,0,1,2,3,4]:
            order=rng.sample(keys,len(keys))
            finish=rng.choice([start+1,start+2,None])
            i=rng.randrange(len(keys))
            rows.append(dict(start=start,finish=finish,n=len(keys),
                scores=dict(bm25=list(range(6,0,-1))),
                items=[dict(fact=x,votes=[dict(sign=1)] if j==i else []) for j,x in enumerate(order)]))
        result=list(robust(rows))
        target=[next(x["fact"] for x in row["items"] if x["votes"]) for row in rows]
        # Integer starts: all distinct visibility patterns of a release inside
        # the interval have an integer representative. Release 4 may stand for infinity.
        clocks=[range(r["start"],min(4,r["finish"] or 4)+1) for r in rows]
        for times in product(*clocks):
            total+=1
            # Enumerate all feasible admission masks. Each bit denotes one
            # positive vote. A reader may decline a vote even if it is visible.
            paths={0}
            for t,(_,_,cannot,must) in enumerate(result):
                released=[j for j in range(t) if times[j]<rows[t]["start"]]
                panel=[item["fact"] for item in rows[t]["items"]]
                def gets_hit(past):
                    return target[t] in sorted(panel,key=past.count,reverse=True)[:3]
                if must:
                    assert gets_hit([target[j] for j in released])
                admit={mask | (1<<t) for mask in paths
                       if gets_hit([target[j] for j in released if mask & (1<<j)])}
                if cannot:
                    assert not admit
                    blocked+=must
                paths.update(admit)
    assert (total,blocked)==(34132,1804)
    print(total,"clock assignments checked,",blocked,"robust hit instances")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    check()
