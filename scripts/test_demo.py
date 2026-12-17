"""Verify the embedded replay and game against the recorded evidence."""
import json
import unittest

from build_demo import ROOT, RUNS
from run_brake import state_for


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        page = (ROOT / "demo/index.html").read_text()
        cls.data, _ = json.JSONDecoder().raw_decode(page.split("const data=", 1)[1])
        cls.questions = {q["question_id"]: q for q in
                         json.loads((ROOT / "data/full_questions.json").read_text())["questions"]}
        cls.report = json.loads((ROOT / "runs/full/analysis.json").read_text())

    def test_replay_inputs_and_costs(self):
        for case in self.data["cases"]:
            qid = case["qid"]
            model = RUNS[case["variant"]]
            folder = ROOT / "runs/full"
            trace = json.loads((folder / model / f"{qid}.json").read_text())
            text = "".join(chunk for _, chunk in trace["reasoning_deltas"])
            checks = json.loads((folder / "brake" / model / f"{qid}.json").read_text())["checks"]
            key = "low_plus_brake" if case["variant"] else "headline"
            ref = next(r for r in self.report[key]["per_question"] if r["qid"] == qid)
            self.assertEqual(sum(c["inputs"] for c in case["checks"]), ref["check_input_tokens"])
            for ck in case["checks"]:
                raw = next(r for r in checks if r["char_end"] == ck["char"])
                self.assertEqual(ck["state"], state_for(self.questions[qid], text[:ck["char"]], 2500))
                self.assertEqual(ck["p"], raw["settled_probabilities"][ck["top"]])
                self.assertEqual(ck["not_yet"], raw["settled_probabilities"]["not_yet"])
                self.assertEqual(ck["dt"], raw["decision_seconds"])

    def test_challenge_prefixes(self):
        seen = {c["qid"] for c in self.data["cases"]}
        self.assertEqual(len(self.data["rounds"]), 3)
        for game in self.data["rounds"]:
            qid = game["qid"]
            self.assertNotIn(qid, seen)
            seen.add(qid)
            ref = next(r for r in self.report["headline"]["per_question"] if r["qid"] == qid)
            self.assertEqual(game["result"], ref)
            trace = json.loads((ROOT / "runs/full" / RUNS[""] / f"{qid}.json").read_text())
            text = "".join(chunk for _, chunk in trace["reasoning_deltas"])
            for step in game["steps"]:
                end = step["end"]
                self.assertEqual(text[end-2500:end], step["window"])
                if end == ref["checkpoint_chars"]:
                    self.assertEqual(step["tokens"], ref["think_tokens_used"])


if __name__ == "__main__":
    unittest.main()
