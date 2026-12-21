import unittest
from panel import standings


class TableTest(unittest.TestCase):
    def test_points_and_order(self):
        table = standings([("A","B",1,0),("B","A",2,2)])
        self.assertEqual(list(table), ["A","B"])
        self.assertEqual(table["A"], [2,1,1,0,3,2,4,["G","B"]])
        self.assertEqual(table["B"][6], 1)
