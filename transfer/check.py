"""Check paired results, aggregate the paper tables, and optionally compare a rerun."""
import argparse, csv, statistics
from pathlib import Path

def read(folder,name,**kw):
    with (folder/(name+".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in kw.items())]

def total(rows,field):
    return sum(int(x[field]) for x in rows)

def report(ref):
    for m in [1,60]:
        kw=dict(minutes=m,width=4)
        t=read(ref,"time",permutation=0,decay="0.01",**kw)
        a=read(ref,"sat",**kw)
        z=read(ref,"policies",**kw)
        q=read(ref,"recency",**kw)
        h=read(ref,"sensitivity",seed=0,minutes=m)
        c=read(ref,"cost",**kw)
        if m==1:
            assert [total(t,k) for k in ("live_tied","live_lost","live_gained")]==[149,9,6]
        assert len(t)==len(a)==len(h)==len(q)==len(c)==len(z)==10
        for s,x,y,u,v,p in zip(t,a,c,q,h,z,strict=True):
            assert len({r["bank"] for r in [s,x,y,u,v,p]})==1
            assert y.items()<=x.items()
            assert s["outside"]==u["external"]
            assert u["forced"]==x["necessary"]==v["forced"]
            assert x["fixed"]==v["fixed"] and p["single"]==u["single"]
            assert s["live_sets"]==v["live_sets"] and s["live"]==v["live"]
        stats=[total(t,k) for k in ("reference","logged","live","live_sets")]
        bounds=[total(q,"single")]+[total(a,k) for k in ("necessary","fixed","minimum","min_fixed")]
        assert sum(int(x['only_single_fails'])>0 for x in z)=={1:7,60:9}[m]
        assert total(z,'best_of_seven')=={1:83,60:265}[m]
        assert total(h,'both_zero')=={1:111,60:951}[m]
        assert stats==({1:[502,499,499,160],60:[67,75,73,998]})[m]
        assert bounds==({1:[122,60,114,83,135],60:[365,157,353,262,434]})[m]
        print(m,"minutes",stats,bounds,"greedy",total(z,"best_of_seven"),
              "failures",sum(int(r["only_single_fails"])>0 for r in z),
              "both zero",total(h,"both_zero"))
        for method in ["horn","sat"]:
            times=[]
            for i in range(5):
                rows=read(ref,"timings",minutes=m,repeat=i)
                assert len(rows)==10
                times.append(sum(float(r[method+"_build"])+float(r[method+"_query"]) for r in rows))
            print(method,"median incl build",round(statistics.median(times),4))
    for name in ("time","utility"):
        for row in read(ref,name):
            for path in ("live","logged"):
                assert int(row[path])==int(row["reference"])-int(row[path+"_lost"])+int(row[path+"_gained"])
            if row["width"]=="3" or row.get("decay")=="0.0":
                assert int(row["live_sets"])==int(row["logged_sets"])==0
    for k in ["reference","logged","live","static","live_sets"]:
        print("utility",k,[total(read(ref,"utility",width=5,permutation=i),k) for i in range(6)])
    for a in ("broadcast","individual","permuted"):
        delta=[]
        leave_one=[]
        for s in range(6):
            data=read(ref,"credit",permutation=s,assignment=a)
            assert len(data)==10
            assert total(data,"positive")==(3225 if a=="broadcast" else 699)
            delta.append(total(data,"reference")-total(data,"logged"))
            loo=[delta[-1]-(int(r["reference"])-int(r["logged"])) for r in data]
            leave_one.append((min(loo),max(loo)))
        assert delta=={"broadcast":[-27,-20,-15,-30,-23,-13],"individual":[7,3,4,4,13,17],
                       "permuted":[2,-10,-2,6,2,11]}[a]
        if a=="broadcast":
            assert leave_one[0]==(-29,-17)
        if a=="individual":
            assert leave_one[0]==(3,8) and sum(lo<=0 for lo,hi in leave_one[1:])==3
        print(a,delta,"leave-one-bank-out",leave_one)
    for m in [1,5,15,60]:
        print("LangChain",m,[[total(read(ref,"sensitivity",minutes=m,seed=s),k) for s in range(6)]
                         for k in ("live_sets","forced")])
    batches=read(ref,"counts")
    assert len(batches)==873 and total(batches,"quantity")==882
    for k in ("single","flexible","fixed"):
        rows=[r for r in batches if int(r[k])]
        print("votes",k,len(rows),total(rows,"quantity"),sum(int(r[k])-int(r['read'])>10 for r in rows))
    print("sixth query",read(ref,"sixth"))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--compare",action="store_true")
    args=p.parse_args()
    ref=Path("reference")
    report(ref)
    if args.compare:
        for f in sorted(ref.glob("*.csv")):
            if f.name=="timings.csv":continue
            assert f.read_bytes()==(Path("out")/f.name).read_bytes(), f.name
            print("Matches",f.name)
