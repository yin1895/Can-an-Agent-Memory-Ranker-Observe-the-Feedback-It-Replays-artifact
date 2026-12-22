"""Render a standalone offline explanation from the released numeric tables."""
from pathlib import Path
import argparse,csv,json

def rows(base,name):
    with (base/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))

def data(root):
    a=rows(root,"primary")
    totals={z["part"]:{k:int(v) for k,v in z.items() if k!="part"} for z in a}
    costs={int(z["free_prior"]):{k:int(v) for k,v in z.items() if k not in ("part","free_prior")}
           for z in rows(root,"outside_summary") if z["part"]=="ABCD"}
    u=rows(root,"uncertainty")
    kdata={}
    for z in u:
        if z['slice']=="bm25" and z['warm']=="0":
            kdata.setdefault(int(z["k"]),{})[z["measure"]]=int(z["amount"])
    assert kdata[3]["impossible_in_full"]==totals["ABCD"]["invalid"]
    assert all(z["lost"]-z["gained"]==z["full"]-z["closed"] for z in kdata.values())
    example={z["sid"]+("-P" if z["fact"]=="20001033" else "-Q"):
            {k:int(v) if v else None for k,v in z.items()} for z in rows(root,"example")
            if z["sid"] in ("20001092","20001329","20001564")}
    assert len(example)==6
    routes={z["policy"]:{k:int(v) for k,v in z.items() if k not in ("policy","bound","part")}
            for z in rows(root,"channels") if z["part"]=="ABCD"}
    for z in rows(root,"paired_channels"):
        if z["part"]=="ABCD" and z["contrast"]=="full_minus_closed":
            routes[z["policy"]].update({k:float(z[k]) for k in ("micro","lo","hi")})
    panels = rows(root.parent/"figo","opening")
    case = [{k:(int(v) if v else None) for k,v in r.items() if not k.endswith("_top3")}
            for r in panels]
    assert len(case)==8 and case[0]["repo"]==10000442 and case[-1]["scored"]==1
    assert [x["visible_rank_X"] for x in case[:-1]]==[4]*7
    assert all(x["full_hits"]==x["visible_hits"]==x["one_hits"]==1 for x in case[-1:])
    plans = rows(root.parent/"figo","overlap")
    certificate = json.loads((root.parent/"supplement"/"witness.json").read_text(encoding="utf8"))
    pool = {k:sum(int(x[k]) for x in plans)
            for k in ("scored_votes", "full", "closest", "shared", "full_only", "closed_only")}
    pool["weight_limit"] = certificate["upper_bounds"]["H+I"]
    pool["max_intersection"] = certificate["upper_bounds"]["I"]
    assert len(plans)==totals["ABCD"]["scored_repos"]
    assert pool["full"]==pool["closest"]==totals["ABCD"]["full"]
    assert pool["shared"]+pool["full"]==pool["weight_limit"]
    assert pool["full_only"]==pool["closed_only"]==certificate["minimum_replacements"]
    assert pool["full"]==pool["shared"]+pool["full_only"]
    assert kdata[3]["full"]-kdata[3]["lost"]==kdata[3]["closed"]-kdata[3]["gained"]
    return dict(totals=totals,costs=costs,depth=kdata,example=example,routes=routes,
                case=case,pool=pool)

def render(root):
    value=json.dumps(data(root/"summary"),separators=(',',':'),ensure_ascii=True,allow_nan=False)
    template=(root/"explorer.template").read_text(encoding="utf8")
    assert template.count("@@REPLAY@@")==1 and '<' not in value
    return template.replace("@@REPLAY@@",value)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    p.add_argument("--out",type=Path,default=Path("explorer.html"))
    a=p.parse_args()
    a.out.write_text(render(a.root),encoding="utf8",newline="\n")
