"""Compare the direct and compressed encodings to complete enumeration."""
import random,unittest
from test_certificates import fixture
import closure,repair

class Tests(unittest.TestCase):
    def test_measures(self):
        rng=random.Random(2026122201)
        for _ in range(100):
            g=fixture(rng,rng.randint(2,6))
            k=rng.choice([1,2,3])
            for s in g:
                s["scores"]={"bm25":[1/(i+1) for i in range(s["n"])],
                             "dense":sorted((rng.choice([-.1,.2,.23,.3,.4]) for _ in range(s["n"])),reverse=True)}
                s["ranks"]["dense"]=s["ranks"]["bm25"]
            for mode,signed in (("bm25",False),("bm25",True),("ema",False),
                                ("log",False),("signed_log",True)):
                for w in (0,.5):
                    T=closure.build(g,k,mode,w,signed)
                    for fix in (False,True):
                        v=closure.brute(T,fix)
                        self.assertEqual(closure.solve(T,fix)[0],v)
                        self.assertEqual(closure.solve(T,fix,sweep=False)[0],v)
                        if not w and mode=="bm25":
                            self.assertEqual(repair.brute(repair.compile_trace(g,k,keep_truth=True,signed=signed),fix),v)
if __name__=="__main__":unittest.main()
