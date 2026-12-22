"""Small signed histories with endogenous visibility and coupled normalization."""
import unittest,random,itertools
from collections import defaultdict
import memrl,hybrid
from test_certificates import fixture

def enumerate_history(g,P):
    F,C=hybrid.pair(g,P)
    events=[(j,i,a,v["sign"]) for j,s in enumerate(g) for i,it in enumerate(s["items"])
            for a,v in enumerate(it["votes"]) if s["finish"] is not None]
    allwins=set()
    opt=goal=10**9
    for bits in itertools.product([0,1],repeat=len(events)):
        head=defaultdict(float);queue=[]
        visible=True;same=True;pay=0;force=True;hits=set()
        for j,s in enumerate(g):
            scores=defaultdict(float)
            for end,b,i,a,f,z in sorted(queue):
                if end<s["start"]:scores[f]=scores[f]*.7+.3*z
            chosen=memrl.decision(s["scores"]["dense"],[scores[it["fact"]] for it in s["items"]],
                       'hybrid',P.k,random.Random(11),0.,P.gate,P.keys,P.params)
            same=same and chosen==F[j]
            for i in chosen:hits.add((j,i))
            for (b,i,a,z),on in zip(events,bits):
                if b!=j:continue
                if i in chosen and not on:force=False
                if not on:continue
                if i not in chosen:visible=False;pay+=1
                queue.append((s["finish"],j,i,a,s["items"][i]["fact"],z))
        if same:
            opt=min(opt,pay)
            if force:goal=min(goal,pay)
        if visible:allwins.update(hits)
    return F,C,opt,goal,allwins

class Coupled(unittest.TestCase):
    def test_normalization(self):
        rng=random.Random(3039)
        for _ in range(80):
            g=fixture(rng,rng.randint(2,5))
            for s in g:
                s["scores"]={"dense":[rng.choice([0.,.1,.2,.225,.3,.4,.5]) for i in range(s["n"])]}
            P=hybrid.Policy("small",rng.choice([4,5,None]),rng.choice([-.1,.15]),
                                (.2,.13,rng.choice([-10.,-.4])),rng.choice([1,2,3]))
            F,C,opt,goal,avail=enumerate_history(g,P)
            self.assertEqual(goal,hybrid.repair(g,P,F)[0])
            self.assertEqual(opt,hybrid.repair(g,P,F,False)[0])
            import packed
            panels,D,last,hidden=hybrid.target_query(g,P,F)
            for mode,y in [(True,goal),(False,opt)]:
                got,_,_=packed.solve(panels,D,last,P,mode,goal)
                self.assertEqual(got,y)
                self.assertEqual(packed.solve(panels,D,last,P,mode,goal,block_threshold=0)[0],y)
            counts,_=hybrid.obstruction(g,P,F,C)
            true_invalid=sum(1 for j,s in enumerate(g) for i,it in enumerate(s['items'])
                          for v in it['votes'] if v['sign']==1 and s['n']>=5 and i in F[j] and (j,i) not in avail)
            self.assertLessEqual(counts["invalid"],true_invalid)
if __name__=="__main__":unittest.main()
