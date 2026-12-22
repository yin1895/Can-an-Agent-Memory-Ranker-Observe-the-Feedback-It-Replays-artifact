"""Independent checker rejects forged costs, witnesses and purported obstructions."""
from copy import deepcopy
import unittest
from test_certificates import slate
import certify,verify

def item(t,order,up):
    s=slate(t,t+1,order,[(key,1) for key in up])
    s['scores']={'bm25':list(range(5,0,-1))}
    return s

class TestChecker(unittest.TestCase):
    def setUp(self):
        # An omitted fact in a five-key slate is promoted only by an outside vote.
        self.s=[item(0,[0,1,2,3,4],[4]),item(2,[0,1,2,3,4],[4])]
        self.doc=certify.create(self.s)[0]
        self.data={'slates':self.s}
        self.assertEqual(verify.check(self.data,self.doc)['invalid'],1)
        self.assertEqual(self.doc['counts']['minimum'],1)

    def test_forged_increments(self):
        for key in ["cold","fixed","prior","fixed_prior"]:
            z=deepcopy(self.doc)
            z['records'][0][key]['cost']+=1
            with self.assertRaises(AssertionError):verify.check(self.data,z)
        z=deepcopy(self.doc)
        z["records"][0]["cold"]["dual"]=[]
        with self.assertRaises(AssertionError):verify.check(self.data,z)

    def test_illegal_action(self):
        z=deepcopy(self.doc)
        z['records'][0]['trajectory']=[[0,4,1]]
        with self.assertRaises(AssertionError):verify.check(self.data,z)

    def test_wrong_event(self):
        z=deepcopy(self.doc)
        z['records'][0]['impossible'][0][-1]=3
        with self.assertRaises(AssertionError):verify.check(self.data,z)

if __name__=="__main__":unittest.main()
