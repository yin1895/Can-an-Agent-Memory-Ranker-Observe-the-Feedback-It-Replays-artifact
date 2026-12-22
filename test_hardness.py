"""Sanity check a reduction. The written proof applies to arbitrary cubic graphs."""
import itertools,unittest
import joint
from test_certificates import slate

def encode(n,neighbors):
    g=[]
    pads=list(range(n,n+4))
    for v in range(n):
        g.append(slate(2*v,2*v+1,[v]+pads,[(v,1)]))
    for v in range(n):
        nb=sorted(neighbors[v])
        assert v not in nb and len(nb)<=3
        ts=2*(n+v)
        g.append(slate(ts,ts+1,nb+pads[:4-len(nb)]+[v],[(v,1)]))
    return g

def optimum(n,edges):
    return max(m.bit_count() for m in range(1<<n)
               if all(not((m>>u)&(m>>v)&1) for u,v in edges))

def domination(nb):
    n=len(nb)
    return min(m.bit_count() for m in range(1<<n)
               if all(any((m>>u)&1 for u in nb[v]|{v}) for v in range(n)))

def regular(n):
    """Labeled, simple, 3-regular graphs. Complete each vertex once in order."""
    def grow(v,nb):
        if v==n:
            yield nb
            return
        fill=3-len(nb[v])
        options=[u for u in range(v+1,n) if len(nb[u])<3]
        for subset in itertools.combinations(options,fill):
            b=[set(a) for a in nb]
            for u in subset:b[u].add(v);b[v].add(u)
            yield from grow(v+1,b)
    yield from grow(0,[set() for _ in range(n)])

class Hardness(unittest.TestCase):
    def test_primary_depth(self):
        for n,total in [(4,1),(6,70)]:
            graphs=list(regular(n))
            self.assertEqual(len(graphs),total)
            for nb in graphs:
                self.assertTrue(all(len(a)==3 for a in nb))
                g=encode(n,nb)
                want=2*n-domination(nb)
                self.assertEqual(joint.dynamic(g,3,"bm25")[0],want)
                self.assertEqual(joint.solve(g,3,"bm25")[0],want)
    def test_all_graphs(self):
        tested=0
        for n in range(1,6):
            pairs=list(itertools.combinations(range(n),2))
            for mask in range(1<<len(pairs)):
                edges=[e for j,e in enumerate(pairs) if (mask>>j)&1]
                nb=[set() for v in range(n)]
                for u,v in edges:nb[u].add(v);nb[v].add(u)
                if max(map(len,nb))>3:continue
                g=encode(n,nb)
                self.assertEqual(joint.dynamic(g,1,"bm25")[0],n+optimum(n,edges))
                tested+=1
        self.assertEqual(tested,1+2+8+64+768)
    def test_cubic(self):
        for n,edges in [
            (6,list(itertools.product(range(3),range(3,6)))),
            (8,[(i,i^(1<<b)) for b in range(3) for i in range(8) if i<i^(1<<b)]),
            (10,[(i,(i+1)%5) for i in range(5)]+[(i+5,(i+2)%5+5) for i in range(5)]+[(i,i+5) for i in range(5)])]:
            nb=[set() for _ in range(n)]
            for u,v in edges:nb[u].add(v);nb[v].add(u)
            self.assertTrue(all(len(z)==3 for z in nb))
            self.assertEqual(joint.dynamic(encode(n,nb),1,"bm25")[0],n+optimum(n,edges))
            self.assertEqual(joint.dynamic(encode(n,nb),3,"bm25")[0],2*n-domination(nb))

if __name__=="__main__":unittest.main()
