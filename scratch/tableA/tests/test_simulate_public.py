"""Tests de la selección de casos públicos para la simulación."""

import unittest

from simulate_public import select_cases


class SelectionTests(unittest.TestCase):
    def test_selection_is_by_phenotype(self):
        public = (
            [{"case_id": f"THIGH_{i:03d}", "phenotype": "HMERF"} for i in range(1, 5)]
            + [{"case_id": f"THIGH_{i:03d}", "phenotype": "Control"} for i in range(10, 14)]
        )
        selected = select_cases(public, {"HMERF": 2, "Control": 1})
        self.assertEqual([c["phenotype"] for c in selected], ["HMERF", "HMERF", "Control"])
        self.assertEqual([c["case_id"] for c in selected], ["THIGH_001", "THIGH_002", "THIGH_010"])

    def test_missing_phenotype_is_ignored(self):
        selected = select_cases([{"case_id": "THIGH_001", "phenotype": "IBM"}], {"HMERF": 2})
        self.assertEqual(selected, [])


if __name__ == "__main__":
    unittest.main()
