"""Check gating, agreement, retry behavior and cost accounting offline."""
import unittest
from analyze_hybrid import ap, full, replay


class HybridTests(unittest.TestCase):
    def setUp(self):
        ap.SCHEDULE.update(full.HEADLINE)
        self.row = dict(qid=1, gold="C", final="C", think_tokens=8000, think_chars=8000,
                        checks=[dict(char_end=n, received_chars=n, http_status=200, usage={"input_tokens":100},
                                     settled_probabilities={"B": .9, "not_yet": .1})
                                for n in [4000, 6000, 8000]])

    def run_case(self, first="", second="", agree=False):
        text = first.rjust(4000) + second.rjust(2000) + "Option B".rjust(2000)
        return replay(self.row, text, "ABC", "mention", agree)

    def test_no_trigger(self):
        result = self.run_case()
        self.assertEqual((result["calls"], result["answer"], result["tokens"]), (0, "C", 8000))

    def test_agreement(self):
        for agree, calls, tokens in [(False, 1, 4000), (True, 2, 6000)]:
            result = self.run_case("Option A", "Option B", agree)
            self.assertEqual((result["calls"], result["tokens"], result["answer"], result["checks"]),
                             (calls, tokens, "B", calls * 100))

    def test_no_lookahead(self):
        result = self.run_case("", "Option B")
        self.assertEqual((result["calls"], result["stop_char"]), (1, 6000))

    def test_continue_after_uncertainty(self):
        self.row["checks"][0]["settled_probabilities"] = {"not_yet": .95, "B": .05}
        result = self.run_case("Option B", "Option B")
        self.assertEqual((result["calls"], result["stop_char"]), (2, 6000))


if __name__ == "__main__":
    unittest.main()
