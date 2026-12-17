"""Regression checks for scoring and recorded-time accounting. No network."""
import json
import unittest

import analyze_full as full
from analyze_pilot import ROOT, brake, load, stop_tokens, SCHEDULE
from run_thinker import final_letter


class Scoring(unittest.TestCase):
    def test_formats(self):
        for text, expected in [
                (r"$$\boxed{A)}$$", "A"), ("**Answer:** A", "A"),
                ("A is a variable.\n" + r"$$\boxed{F) \ 50 \text{ cm}, \ -200 \text{ cm}}$$", "F"),
                ("**Final answer:** (B)", "B"), (r"\boxed{\text{C}}", "C"),
                ("**F**", "F"), ("(F).", "F"), ("", None),
                ("Answer: J", None), ("Answer: apple", None)]:
            with self.subTest(text=text):
                self.assertEqual(final_letter(text, 6), expected)

    def test_score_changes_from_archives(self):
        for folder, expected in [(full.FULL, {8525: "A"}), (full.LOW, {10235: "A", 9673: "F"})]:
            rows = load(folder, "runs/full")
            self.assertEqual({r["qid"]: r["final"] for r in rows if r["final"] != r["archived_final"]},
                             expected)


class Accounting(unittest.TestCase):
    def setUp(self):
        self.addCleanup(SCHEDULE.update, SCHEDULE.copy())
        SCHEDULE.update(full.HEADLINE)

    def test_chunk_boundary_and_late_reply(self):
        check = dict(char_end=4000, received_chars=4250, usage={"input_tokens": 100},
                     settled_probabilities={"B": .91}, thinking_seconds_at=5, decision_seconds=.5)
        row = dict(think_tokens=1000, think_chars=5000, final="A", checks=[check], think_end_s=6)
        self.assertEqual(brake(row, .90, "choice"), (0, "B", 850, 100, 5.5))
        check.update(received_chars=5000, decision_seconds=1)
        self.assertEqual(brake(row, .90, "choice"), (None, "A", 1000, 100, 6))
        with self.assertRaises(ValueError):
            stop_tokens(row, dict(check, received_chars=3999))

    def test_reconcile_all_stops(self):
        report = json.loads((ROOT / "runs/full/analysis.json").read_text())
        for folder, key in [(full.FULL, "headline"), (full.LOW, "low_plus_brake")]:
            group = report[key]
            self.assertEqual(sum(p["check_input_tokens"] for p in group["per_question"]), group["check_tokens"])
            self.assertEqual(sum(p["think_tokens_used"] for p in group["per_question"]), group["think_tokens_brake"])
            for p in group["per_question"]:
                if not p["early"]:
                    self.assertEqual(p["think_tokens_used"], p["think_tokens_full"])
                    continue
                qid = p["qid"]
                trace = json.loads((ROOT / folder / f"{qid}.json").read_text())
                checks = json.loads((ROOT / "runs/full/brake" / folder.split("/")[-1] / f"{qid}.json").read_text())
                check = checks["checks"][p["stop_check"]-1]
                reply = check["thinking_seconds_at"] + check["decision_seconds"]
                chunks = trace["reasoning_deltas"]
                self.assertLess(reply, chunks[-1][0])
                self.assertEqual(sum(len(s) for t, s in chunks if t <= reply), p["received_chars"])
                self.assertGreaterEqual(p["received_chars"], p["checkpoint_chars"])


if __name__ == "__main__":
    unittest.main()
