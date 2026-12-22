"""Exhaustive checks of the local bounds, including an unbounded prior component."""
from itertools import product
import random
import unittest
from attribution import graph,bound
from test_certificates import fixture
import repair

class TestRanges(unittest.TestCase):
    def test_local_integer_bounds(self):
        rng=random.Random(180835)
        checked=0
        for _ in range(160):
            g=fixture(rng,6)
            tr=repair.compile_trace(g,3,keep_truth=True)
            if not any(h for u,v,q,h,t,i in tr.grants):continue
            opt,x,dual=repair.optional(tr,certificate=True)
            edges=set(repair.edges(tr,False))
            adj=graph(edges,x)
            best=graph(edges,x,dual)
            feasible=[]
            for increments in product(*(range(q+1) for u,v,q,h,t,i in tr.grants)):
                z=[0]
                for d,(u,v,*_) in zip(increments,tr.grants,strict=True):
                    z.append(z[u]+d)
                if any(z[v]-z[u]<w for u,v,w in edges):continue
                cost=repair.audit(tr,z,False)
                feasible.append((cost,z))
            self.assertEqual(min(c for c,z in feasible),opt)
            for u,v,q,hidden,t,i in tr.grants:
                if not hidden:continue
                checked+=1
                for a,pool in [(adj,feasible),(best,[(c,z) for c,z in feasible if c==opt])]:
                    by_enumeration=[z[v]-z[u] for c,z in pool]
                    self.assertEqual(min(by_enumeration),bound(a,x,u,v,True)[0])
                    self.assertEqual(max(by_enumeration),-bound(a,x,v,u,True)[0])
        self.assertGreater(checked,100)

    def test_unanchored_component(self):
        # Initial count may be arbitrarily large. Difference still has finite bounds.
        x=[0,9,11,10]
        a=graph({(0,1,0),(0,3,0),(1,2,0),(2,1,-2),(1,3,1),(3,2,0)},x)
        self.assertEqual(bound(a,x,1,2,True)[0],1)
        self.assertEqual(bound(a,x,2,1,True)[0],-2)

    def test_different_minima(self):
        # One of two units is needed, neither of the two is forced.
        x=[0,1,1]
        a=graph({(0,1,0),(1,0,-1),(1,2,0),(2,1,-1),(0,2,1)},x,[(0,2,1,1)])
        self.assertEqual([bound(a,x,t,t+1,True)[0] for t in (0,1)],[0,0])
        self.assertEqual(bound(a,x,0,2,True)[0],1)

if __name__=="__main__":unittest.main()
