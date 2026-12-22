"""Exhaustive independent checks on small, overlapping trace histories."""
import unittest,itertools,random,sys
from collections import Counter
import repair,joint,reach

def slate(t,finish,base,votes):
    return dict(repo=1,sid=t,start=t,finish=finish,n=len(base),
        items=[dict(fact=x,votes=[dict(sign=z) for key,z in votes if x==key]) for x in base],
        ranks={"bm25":[(j,1) for j in range(len(base))]})

def fixture(rng,num):
    g=[]
    for j in range(num):
        t=2*j
        k=rng.randint(4,7);pool=rng.sample(range(8),k)
        votes=[(rng.choice(pool),rng.choice([-1,1,1,1])) for _ in range(rng.choice([1,1,1,2]))]
        g.append(slate(t,t+rng.randint(0,4),pool,votes))
    return g

def attainable(g,k,bonus):
    keys=[(s["sid"],i) for s in g for i,it in enumerate(s["items"]) for v in it["votes"] if v["sign"]>0]
    reach_set=set();largest=-1
    for mask in itertools.product([0,1],repeat=len(keys)):
        history=[];good=set();j=0;count=0
        for s in g:
            h=Counter(x for end,x in history if end<s["start"])
            def order(i):
                q=h[s["items"][i]["fact"]]
                return ((-q if bonus=="lex" else i-bonus*q),i)
            selected=set(sorted(range(s["n"]),key=order)[:k])
            for i,it in enumerate(s["items"]):
                if i in selected and s["n"]>=5:
                    good.add((s["sid"],it["fact"]))
                    count+=sum(v["sign"]==1 for v in it["votes"])
                for v in it["votes"]:
                    if v['sign']>0:
                        if i in selected and mask[j] and s['finish'] is not None:
                            history.append((s['finish'],it['fact']))
                        j+=1
        reach_set.update(good);largest=max(largest,count)
    return reach_set,largest

class AuditTests(unittest.TestCase):
    def test_mandatory_vs_optional(self):
        g=[slate(0,1,[0,1],[(0,1),(1,1)]),slate(2,3,[1,0],[])]
        tr=repair.compile_trace(g,1,keep_truth=True)
        self.assertEqual(repair.least(tr)[0],1)
        self.assertEqual(repair.optional(tr)[0],0)
        self.assertEqual(repair.optional(tr,True)[0],1)

    def test_exact_clock(self):
        g=[slate(0,4,[1,2,3,4,5],[(1,1)]),slate(4,5,[2,1,3,4,5],[(1,1)]),
           slate(6,7,[2,1,3,4,5],[(1,1)])]
        self.assertEqual([z.possible for z in reach.probe(g,1)],[True,False,True])

    def test_signed_negative_unblocks(self):
        g=[slate(0,1,[0,1],[(0,-1)]),slate(2,3,[0,1],[(1,1)])]
        tr=repair.compile_trace(g,1,keep_truth=True,signed=True)
        self.assertEqual(tr.truth[-1][2],{1})
        self.assertEqual(repair.optional(tr)[0],0)

    def test_joint_tradeoff(self):
        g=[slate(0,1,[0,1,2,3,4],[(0,1)]),slate(2,3,[1,0,2,3,4],[(1,1)]),
           slate(4,5,[2,0,1,3,4],[(0,1)])]
        self.assertEqual(sum(x.possible for x in reach.probe(g,1)),3)
        self.assertEqual(joint.dynamic(g,1,"bm25")[0],2)

    def test_need_refinement(self):
        # Two separately seeded keys can collide later. Saturated ties may
        # overstate reach, and forbidding a second admission may understate it.
        g=[slate(0,1,[1,5,6,7,8],[(1,1)]),slate(2,3,[2,5,6,7,8],[(2,1)]),
           slate(6,7,[2,1,5,6,7],[(1,1)]),slate(8,9,[5,2,6,7,8],[(2,1)])]
        self.assertEqual(joint.dynamic(g,1,"bm25",level=1,relax=True)[0],4)
        self.assertEqual(joint.solve(g,1,"bm25")[0],3)
        g.insert(2,slate(4,5,[1,5,6,7,8],[(1,1)]))
        self.assertEqual(joint.dynamic(g,1,"bm25",level=1)[0],4)
        self.assertEqual(joint.solve(g,1,"bm25")[0],5)
        self.assertEqual(joint.solve(g,1,"bm25")[-1],2)

    def test_exhaustive(self):
        rng=random.Random(20261222)
        for i in range(120):
            g=fixture(rng,rng.randint(2,6));k=rng.choice([1,2,3])
            for bonus in ("lex",1,3):
                good,opt=attainable(g,k,bonus)
                for z in reach.probe(g,k,bonus=bonus):
                    self.assertEqual(z.possible,(z.sid,z.item) in good)
                if bonus=="lex":
                    self.assertEqual(joint.dynamic(g,k,"bm25")[0],opt)
                    self.assertEqual(joint.solve(g,k,"bm25")[0],opt)
                    for L in (1,2):
                        self.assertLessEqual(joint.dynamic(g,k,"bm25",level=L)[0],opt)
                        self.assertGreaterEqual(joint.dynamic(g,k,"bm25",level=L,relax=True)[0],opt)
                    self.assertEqual(joint.dynamic(g,k,"bm25",prune=False)[0],opt)
                for signed in (False,True):
                    t=repair.compile_trace(g,k,bonus=bonus,keep_truth=True,signed=signed)
                    fixed=repair.brute(t,True)
                    if not signed:self.assertEqual(repair.least(t)[0],fixed)
                    self.assertEqual(repair.optional(t,True)[0],fixed)
                    self.assertEqual(repair.optional(t)[0],repair.brute(t,False))
if __name__=="__main__":unittest.main()
