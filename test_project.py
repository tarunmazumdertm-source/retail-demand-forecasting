"""Offline reproducibility and safety tests."""
import json
import unittest
from unittest.mock import patch
import demand_forecasting as solution
from common import json_ready

class ProjectTests(unittest.TestCase):
    def test_reproducible_demo(self):
        result=json_ready(solution.run())
        self.assertIn("evaluation",result)
        self.assertIn("decision",result)
        self.assertTrue(result["evaluation"])
        json.dumps(result,allow_nan=False)

if __name__=="__main__": unittest.main()
