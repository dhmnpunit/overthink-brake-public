"""No external connections. Test replays and real reader interruption over a socket pair."""
import json
import socket
import threading
import unittest
from unittest.mock import patch

from stream_brake import ROOT, consume, deltas, recorded, solve

Q = {"question": "Pick", "options": ["one", "two"]}


class StreamTests(unittest.TestCase):
    def test_interrupt_blocked_reader(self):
        reader, writer = socket.socketpair()
        with reader, writer:
            with reader.makefile("rb") as lines:
                reader.settimeout(3)
                payload = {"choices": [{"delta": {"reasoning_content": "Option A".rjust(4000) + " more text"}}]}
                writer.sendall(b"data: " + json.dumps(payload).encode() + b"\n\n")
                waiting = threading.Event()

                def stream():
                    yield from self.notify_wait(deltas(lines), waiting)

                def decide(end, prefix):
                    if not waiting.wait(1):
                        raise RuntimeError("reader did not continue")
                    return {"A": .91, "B": .09}

                result = consume(Q, stream(), decide, lambda: reader.shutdown(socket.SHUT_RDWR))
                self.assertEqual((result["answer"], result["stop_char"]), ("A", 4000))

    @staticmethod
    def notify_wait(stream, event):
        for item in stream:
            yield item
            event.set()

    def test_late_decision(self):
        release = threading.Event()

        def stream():
            yield "Option A".rjust(4000), ""
            yield "Option A".rjust(2000), ""
            yield "", "B"
            release.set()

        def decide(end, prefix):
            release.wait(2)
            return {"A": .97}

        result = consume(Q, stream(), decide, self.fail)
        self.assertEqual((result["answer"], result["busy_skips"], result["checks"]), ("B", 1, 1))

    def test_cap_and_failure(self):
        chunks = [("Option A".rjust(4000), ""), ("Option B".rjust(2000), ""), ("", "B")]
        result = consume(Q, chunks, lambda *args: None, self.fail, max_checks=1, synchronize=True)
        self.assertEqual((result["checks"], result["errors"], result["answer"]), (1, 1, "B"))

    @patch("stream_brake.gmi.clean_key", return_value="test")
    @patch("stream_brake.gmi.decide", return_value=(503, None, "", 0))
    @patch("stream_brake.http.client.HTTPSConnection")
    def test_mock_transport(self, connect, decide, key):
        conn = connect.return_value
        response = conn.getresponse.return_value.__enter__.return_value
        response.status = 200
        payload = {"choices": [{"delta": {"reasoning_content": "Option A".rjust(4000) * 3}}]}
        response.__iter__.return_value = [
            b"data: " + json.dumps(payload).encode(), b'data: {"choices":[{"delta":{"content":"B"}}]}',
            b"data: [DONE]"]
        result = solve(Q, max_checks=1)
        self.assertEqual(result["answer"], "B")
        conn.request.assert_called_once()
        decide.assert_called_once()
        conn.close.assert_called_once()

    @patch("stream_brake.gmi.decide", side_effect=AssertionError("Unexpected request"))
    @patch("stream_brake.http.client.HTTPSConnection", side_effect=AssertionError("Unexpected connection"))
    def test_offline_default(self, connect, decide):
        q = next(q for q in json.loads((ROOT / "data/full_questions.json").read_text())["questions"]
                 if q["question_id"] == 9594)
        self.assertEqual(recorded(q)["answer"], "E")
        connect.assert_not_called()
        decide.assert_not_called()

    def test_all_standard_traces(self):
        expected = json.loads((ROOT / "runs/full/hybrid.json").read_text())["standard"]["predictions"]
        questions = json.loads((ROOT / "data/full_questions.json").read_text())["questions"]
        for hybrid, name in [(True, "mention"), (False, "nemotron")]:
            refs = {p["qid"]: p for p in expected[name]}
            for q in questions:
                ref = refs[q["question_id"]]
                result = recorded(q, hybrid=hybrid, max_checks=1000)
                self.assertEqual((result["answer"], result["stop_char"], result["checks"]),
                                 (ref["answer"], ref["stop_char"], ref["calls"]), q["question_id"])
