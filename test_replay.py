"""Unit tests using only synthetic records. No network and no input logs."""
import unittest
from types import SimpleNamespace
from itertools import permutations
import numpy as np
from reconstruct import context,spans,returned_intervals,changed_files,relative
from rank import ranks,area,cover,score,evidence
from gates import at_cost,temporal
from locators import hits
from evaluate import clustered

def stub(sid,ts,te,sign):
    return dict(repo="r",sid=sid,ts=ts,te=te,pr=8,
      items=[dict(fact="f",ref="x.py:4",spans=[("x.py",4,4)],votes=[dict(sign=sign)],reads=[])],
      query="test")

class TestCompiler(unittest.TestCase):
    def test_blocks(self):
        prefix='<problem_statement>\nchange config\n</problem_statement>\nRecent memories from earlier interactions\n'
        item='**Build**\n- Fact: use amber\n- Citations: build.env:4\n'
        hd='## Repository memories for \x60ORG/R\x60\n'
        tail='When a relevant memory is verified, call vote_memory\n'
        s=prefix+hd+item+'## User memories for guest\n'+item+tail
        result=context(s,"org/r")
        self.assertEqual((result[0],len(result[1]),result[2],result[3]),("change config",1,{"use amber"},"late"))
        self.assertEqual(context(prefix+hd+item+item+tail,"org/r"),"duplicate_fact")
        self.assertEqual(context(s,"org/other"),"different_repo")
        self.assertEqual(context(s.replace('vote_memory','store_memory'),"org/r"),"no_vote_instructions")

    def test_spans(self):
        self.assertEqual(spans("a/b.toml:12,18-21; config.ts:L4-L8; /root/Dir/x.py:7","/root"),
                         [("a/b.toml",12,12),("a/b.toml",18,21),("config.ts",4,8),("Dir/x.py",7,7)])
        self.assertEqual(spans("12:40 /else/out.py:10 ../not.py:1", "/root"),[])
        self.assertIsNone(relative("/root2/abc.py","/root"))
        self.assertEqual(returned_intervals("38. x\n39. y\n40. \n42. z"),[[38,39],[42,42]])
        self.assertEqual(returned_intervals("1. a\n2. ...\n3. b"),[[1,1],[3,3]])
        self.assertFalse(returned_intervals("File missing"))
        self.assertEqual(hits({1:'a',2:'b',8:'a',9:'b'},('a','b')),[1,8])
        self.assertEqual(hits({1:'a',3:'b'},('a','b')),[])

    def test_edit(self):
        r=SimpleNamespace(ds=1,fs=1,args=1,cnt=1,f="apply_patch",z="Modified 2 file(s): /r/m.py, /r/n.py")
        self.assertEqual(changed_files(r,"/r"),["m.py","n.py"])
        r.z="Modified 3 file(s): /r/m.py, /r/n.py"
        self.assertEqual(changed_files(r,"/r"),[])

    def test_temporal(self):
        s=[stub("a","2026-01-01","2026-01-05",1),stub("b","2026-01-02","2026-01-04",-1),
           stub("c","2026-01-05","2026-01-07",1),stub("d","2026-01-06","2026-01-08",1)]
        data=dict(slates=s,writes=[("2026-01-05","r",8,"f","a")])
        a=score(data,{})
        self.assertEqual([r["scores"]["up"][0] for r in a],[0,0,0,1])
        self.assertEqual([r["scores"]["net"][0] for r in a],[0,0,-1,0])
        self.assertEqual([r["items"][0]["written"] for r in a],[False,False,False,True])
        item={"reads":[[4,3,8,True,3]]}
        self.assertEqual(evidence(item)["line"],[8])
        self.assertFalse(evidence(item)["solo"])
        d=dict(items=2,ids=np.array([0,0,1]),times=np.array([-1,10,-1]),vid=np.array([0,0,1]),dead=np.array([10,11,12]))
        a,b=temporal(d,np.array([.1,.99,.2]))
        self.assertTrue(np.allclose(a,[.99,.2]))
        self.assertTrue(np.allclose(b,[.1,.99,.2]))
        self.assertTrue(np.allclose(at_cost(a,b,1),[0,1,0]))

    def test_ties(self):
        v=[7,3,3,3,1]; r=ranks(v)
        for i,ab in enumerate(r):
            self.assertAlmostEqual(area(ab,5),sum(cover(ab,k) for k in range(1,5))/4)
        for k in range(6):self.assertAlmostEqual(sum(cover(ab,k) for ab in r),k)
        for n in [0,.3,1,2.5,4.,5]:
            self.assertAlmostEqual(at_cost(np.array(v),np.array(v),n).sum(),n)
        z=clustered([("r",1),("r",1),("b",-1)],reps=30)
        self.assertAlmostEqual(z["micro"],1/3)
        self.assertEqual(z["macro"],0)
        self.assertEqual(z["loo_min"],-1)
if __name__=="__main__":unittest.main()
