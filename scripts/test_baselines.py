"""Small offline tests for the replay rules."""
import unittest

from analyze_baselines import latest, policies, EXPLICIT


class BaselineTests(unittest.TestCase):
    def replay(self, text):
        row = dict(chunk_ends=range(1, len(text)+1), think_tokens=len(text), think_chars=len(text), final="C", checks=[], think_end_s=1)
        return {name: (answer, tokens, early) for name, answer, tokens, _, early in
                policies(text, "ABC", row, (512,))}

    def test_letters(self):
        self.assertIsNone(latest("answer is a number", "ABC"))
        self.assertEqual(latest("Answer: (B). Option D", "ABC"), "B")
        self.assertIsNone(latest("Option B", "ABC", EXPLICIT))
        self.assertEqual(latest("Answer is A. I choose B.", "ABC", EXPLICIT), "B")

    def test_prefix_only(self):
        result = self.replay(" " * 512 + "Answer is B.")
        self.assertEqual(result["extract_512"], (None, 512, True))
        self.assertEqual(self.replay(" " * 512)["cut_512"], ("C", 512, False))
        self.assertEqual(self.replay("Option A" + " " * 512)["extract_512"], ("A", 512, True))

    def test_distinct_mentions(self):
        text = " " * 3800 + "Option B".ljust(200)
        self.assertEqual(self.replay(text)["mention"], ("C", 4000, False))
        self.assertEqual(self.replay(text + " " * 2001)["repeat"], ("C", 6001, False))
        self.assertEqual(self.replay(text + "Option B".ljust(2001))["repeat"], ("B", 6000, True))


if __name__ == "__main__":
    unittest.main()
