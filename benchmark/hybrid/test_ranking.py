import unittest
from ranking import midranks,combine

class TestRanks(unittest.TestCase):
    def test_ties(self):
        self.assertEqual(midranks([3,1,1,5]),[3,1.5,1.5,4])
        self.assertEqual(combine([4,3],[1,2],[2,1])[1],3)
    def test_consensus(self):
        a,b=[0,1,2,3],[3,1,0,2]
        ids=[0,1,2,3]
        self.assertEqual(combine(ids,a,b)[1],1)
        self.assertEqual(combine(ids,a,b),combine(ids,b,[100*x+3 for x in a]))
    def test_reject(self):
        for args in [([],[],[]),([1,1],[1,2],[2,3]),([1],[1],[]),([1],[float('nan')],[3])]:
            with self.assertRaises(ValueError):
                combine(*args)
    def test_constant(self):
        self.assertEqual(combine([1,2,3],[1,1,1],[2,0,1])[1],2)
if __name__=='__main__':unittest.main()
