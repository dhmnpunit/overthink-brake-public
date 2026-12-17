"""Single-question streaming brake. Offline by default, live requests require --live."""
import argparse
import http.client
import json
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from urllib.parse import urlsplit

import gmi
from analyze_baselines import ROOT, latest
from run_brake import LETTERS, questions_for, state_for
from run_thinker import final_letter, prompt_for

MODEL = "XiaomiMiMo/MiMo-V2.6-Flash"


def deltas(lines):
    """Decode the GMI chat stream. Yield reasoning and answer text separately."""
    for raw in lines:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            return
        for choice in json.loads(data).get("choices", []):
            delta = choice.get("delta") or {}
            yield delta.get("reasoning_content") or delta.get("reasoning") or "", delta.get("content") or ""
            if choice.get("finish_reason"):
                return


def consume(question, stream, decide, interrupt, *, hybrid=True, max_checks=8, synchronize=False):
    """Race one in-flight decision against the stream. Skip busy checkpoints.

    decide(end, prefix) returns option probabilities. interrupt() must unblock
    the reader. The caller owns the stream and closes it on return.
    """
    options = LETTERS[:len(question["options"])]
    if not 2 <= len(question["options"]) <= len(LETTERS) or max_checks < 0:
        raise ValueError("Expected 2–10 options and a nonnegative check limit")
    lock = threading.Lock()
    closed = threading.Event()
    result = dict(answer=None, stop_char=None, checks=0, errors=0, busy_skips=0)
    reasoning = content = ""
    next_end = 4000
    pending = None

    def check(end, prefix):
        try:
            probs = decide(end, prefix)
            letter = max(options, key=lambda k: probs.get(k, 0))
            probability = probs[letter]
            if not 0 <= probability <= 1:
                raise ValueError("Invalid probability")
        except Exception:
            with lock:
                result["errors"] += 1
            return
        with lock:
            if closed.is_set() or probability < .90:
                return
            result.update(answer=letter, stop_char=end)
            closed.set()
        interrupt()

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            for piece, answer in stream:
                with lock:
                    if result["stop_char"] is not None:
                        break
                    if answer:
                        closed.set()  # Never replace an answer already being written.
                        content += answer
                    if closed.is_set() or not piece:
                        continue
                    reasoning += piece
                    while next_end <= len(reasoning) and result["checks"] < max_checks:
                        end = next_end
                        next_end += 2000
                        if hybrid and not latest(reasoning[end-2500:end], options):
                            continue
                        if pending and not pending.done():
                            result["busy_skips"] += 1
                            continue
                        result["checks"] += 1
                        pending = pool.submit(check, end, reasoning[:end])
                if synchronize and pending:
                    pending.result()
        except (OSError, http.client.IncompleteRead):
            if result["stop_char"] is None:
                raise
        finally:
            with lock:
                closed.set()
        if pending:
            pending.result()
    if result["stop_char"] is None:
        result["answer"] = final_letter(content, len(options))
    result["received_chars"] = len(reasoning)
    return result


@contextmanager
def connection():
    url = urlsplit(gmi.BASE)
    conn = http.client.HTTPSConnection(url.hostname, timeout=60)
    try:
        yield conn, url.path
    finally:
        conn.close()


def solve(question, *, hybrid=True, max_checks=8):
    """Paid path. One MiMo request plus at most max_checks decisions, no retries."""
    if not 2 <= len(question["options"]) <= 10 or max_checks < 0:
        raise ValueError("Invalid question or check limit")
    key = gmi.clean_key()
    body = dict(model=MODEL, stream=True, max_tokens=8000,
                messages=[dict(role="user", content=prompt_for(question))])

    def decide(end, prefix):
        status, parsed, _, _ = gmi.decide(key, state_for(question, prefix, 2500),
                                         questions_for(question, "choice"), timeout=8)
        if status != 200:
            raise RuntimeError("Decision failed")
        return parsed["answers"]["settled"]["probabilities"]

    with connection() as (conn, path):
        conn.request("POST", path + "/chat/completions", json.dumps(body).encode(), gmi.headers(key))
        transport = conn.sock
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"Thinker returned HTTP {response.status}")

            def interrupt():
                try:
                    transport.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass  # The peer may already have closed.

            return consume(question, deltas(response), decide, interrupt,
                           hybrid=hybrid, max_checks=max_checks)


def recorded(question, **settings):
    """Use saved chunks. Synchronize the reader at checkpoints for deterministic replay."""
    qid = question["question_id"]
    trace = json.loads((ROOT / "runs/full" / MODEL.split("/")[-1] / f"{qid}.json").read_text())
    saved = json.loads((ROOT / "runs/full/brake" / MODEL.split("/")[-1] / f"{qid}.json").read_text())
    replies = {c["char_end"]: c for c in saved["checks"]}
    interrupted = threading.Event()

    def stream():
        for _, chunk in trace["reasoning_deltas"]:
            if interrupted.is_set():
                return
            yield chunk, ""
        yield "", trace["content"]

    def decide(end, prefix):
        return replies[end]["settled_probabilities"]

    return consume(question, stream(), decide, interrupted.set, synchronize=True, **settings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", type=int, default=9594)
    parser.add_argument("--live", action="store_true", help="Spend credit on a new GMI request")
    parser.add_argument("--all-checks", action="store_true", help="Bypass the local mention filter")
    parser.add_argument("--max-checks", type=int, default=8)
    args = parser.parse_args()
    questions = json.loads((ROOT / "data/full_questions.json").read_text())["questions"]
    q = next((q for q in questions if q["question_id"] == args.question), None)
    if not q:
        parser.error("Unknown question ID")
    run = solve if args.live else recorded
    print(json.dumps(dict(mode="live" if args.live else "offline",
                          **run(q, hybrid=not args.all_checks, max_checks=args.max_checks)), indent=2))
