import unittest

from leakage_ablation import audit_recipes, make_recipes
from stem_data import Example


class LeakageAblationTest(unittest.TestCase):
    def test_matched_replacement_preserves_strata_and_audits_swapped_prompts(self):
        control = [Example("+", 7, 2, 9), Example("-", 5, 3, 2)]
        evaluation = [Example("+", 9, 4, 13), Example("-", 9, 3, 6)]
        recipes, cohorts, replacements = make_recipes(control, evaluation, 113, 10)
        self.assertEqual(
            cohorts, {evaluation[0].group: "selected", evaluation[1].group: "unselected"}
        )
        self.assertEqual(replacements, {evaluation[0].group: control[0].group})
        self.assertEqual(recipes["clean"], control)
        self.assertEqual(recipes["verbatim"][0], evaluation[0])
        self.assertEqual(recipes["swapped"][0], Example("+", 4, 9, 13))
        audit = audit_recipes(recipes, evaluation)
        self.assertTrue(
            all(result["strata"] == audit["clean"]["strata"] for result in audit.values())
        )
        self.assertEqual(audit["verbatim"]["exact_matches"], 1)
        self.assertEqual(audit["swapped"]["exact_matches"], 0)
        self.assertEqual(audit["swapped"]["group_matches"], 1)
