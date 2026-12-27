import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


def load_evaluator(name):
    directory = Path(__file__).resolve().parent / name
    with patch.object(sys, "path", [str(directory), *sys.path]):
        return runpy.run_path(str(directory / "eval_utils.py"))["eval_single_sample"]


class ChoiceJudgingTest(unittest.TestCase):
    def test_judge_outcomes(self):
        item = dict(
            index=0, question="Which animal?", A="cat", B="dog", prediction="a pet",
            GT="A", split="val", answer="A", category="animals",
            sub_category="pets", question_id="test",
        )
        for name in ("mmmu", "VideoMME"):
            evaluate = load_evaluator(name)
            for replies, expected, calls, hit in [
                ([" Z ", "A"], "Z", 1, 0),
                (["Failed to obtain answer via API"] * 25, "Z", 25, 0),
                (["A or B", "A"], "A", 2, 1),
                (["Failed to obtain answer via API", "B"], "B", 2, 0),
            ]:
                with self.subTest(benchmark=name, replies=replies[:2]):
                    judge = Mock(model="test-judge")
                    judge.generate.side_effect = replies
                    with patch("time.sleep"), patch("random.choice", return_value="A"):
                        result = evaluate((judge, item))
                    self.assertEqual(result["extracted_answer"], expected)
                    self.assertEqual(result["extraction_success"], expected != "Z")
                    self.assertEqual(result["hit"], hit)
                    self.assertEqual(judge.generate.call_count, calls)
