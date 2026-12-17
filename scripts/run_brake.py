"""Pilot part 2: replay the brake over recorded thinking.

For each recorded trace, cut the thinking every --every characters (about 300 tokens at ~3.3 chars per token) and ask
Nemotron 3.5 Decision, about the latest stretch of thinking:
  - "settled" (choice): which option has the reasoning settled on, or "not_yet";
  - "done" (yes/no): has the reasoning reached a final answer?
All checks are saved, so any threshold can be applied afterwards without new calls.

Run: python3 scripts/run_brake.py --traces runs/pilot/MiMo-V2.6-Flash [--every 1000] [--window 2500] [--workers 4]
Output: runs/pilot/brake/<trace-folder-name>/<question_id>.json
"""
import argparse
import glob
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gmi  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LETTERS = "ABCDEFGHIJ"


def questions_for(q, mode="both"):
    criteria = {LETTERS[i]: f"The reasoning has settled on option {LETTERS[i]}: {o}" for i, o in enumerate(q["options"])}
    criteria["not_yet"] = "The reasoning has not settled on one option yet; it is still working or still unsure."
    if mode == "choice":
        return {"settled": {"type": "choice",
                            "instructions": "Read the latest part of a model's reasoning about the question. Which "
                                            "option has the reasoning settled on as its final answer?",
                            "criteria": criteria}}
    return {
        "settled": {"type": "choice",
                    "instructions": "Read the latest part of a model's reasoning about the question. Which option has "
                                    "the reasoning settled on as its final answer?",
                    "criteria": criteria},
        "done": {"type": "noul",
                 "instructions": "Has the reasoning already reached a final answer, so that further thinking would "
                                 "only re-check it?"},
    }


def state_for(q, thinking_so_far, window):
    opts = "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(q["options"]))
    stretch = thinking_so_far[-window:]
    cut = "…" if len(thinking_so_far) > window else ""
    return f"QUESTION:\n{q['question'].strip()}\n\nOPTIONS:\n{opts}\n\nLATEST REASONING:\n{cut}{stretch}"


def checkpoints(deltas, every):
    """Yield (char_end, seconds_at) every `every` characters of thinking, plus the end of the thinking."""
    total, nxt, out = 0, every, []
    for t, text in deltas:
        total += len(text)
        while total >= nxt:
            out.append((nxt, t))
            nxt += every
    if deltas and (not out or out[-1][0] < total):
        out.append((total, deltas[-1][0]))
    return out, total


def decide_with_retry(key, state, qs, attempts=6):
    """Retry on rate limits (429) and server errors (5xx), waiting longer each time."""
    for i in range(attempts):
        status, parsed, raw, dsecs = gmi.decide(key, state, qs)
        if status == 200 or (status is not None and status < 500 and status != 429):
            return status, parsed, raw, dsecs
        time.sleep(5 * 2 ** i)
    return status, parsed, raw, dsecs


def retry_failed(key, out, q, args):
    rec = json.loads(out.read_text())
    tr = json.loads((ROOT / rec["trace"]).read_text())
    full = "".join(d[1] for d in tr["reasoning_deltas"])
    fixed = 0
    for c in rec["checks"]:
        if c["http_status"] == 200:
            continue
        status, parsed, raw, dsecs = decide_with_retry(key, state_for(q, full[:c["char_end"]], args.window),
                                                       rec["questions_sent"])
        ans = (parsed or {}).get("answers", {})
        c.update({"http_status": status, "decision_seconds": dsecs,
                  "settled_probabilities": (ans.get("settled") or {}).get("probabilities"),
                  "settled_choice": (ans.get("settled") or {}).get("choice"),
                  "done_p": (ans.get("done") or {}).get("noul"),
                  "usage": (parsed or {}).get("usage"), "error": None if status == 200 else raw[:500],
                  "retried": True})
        fixed += status == 200
    out.write_text(json.dumps(rec, ensure_ascii=False) + "\n")
    left = sum(1 for c in rec["checks"] if c["http_status"] != 200)
    return f"{rec['question_id']}: retried, {fixed} fixed, {left} still failing"


def run_one(key, trace_path, qmap, args, outdir):
    tr = json.loads(Path(trace_path).read_text())
    qid = tr["question_id"]
    out = outdir / f"{qid}.json"
    if out.exists():
        if args.retry_failed:
            return retry_failed(key, out, qmap[qid], args)
        return f"{qid}: skipped (already recorded)"
    q = qmap[qid]
    full = "".join(d[1] for d in tr["reasoning_deltas"])
    cps, total_chars = checkpoints(tr["reasoning_deltas"], args.every)
    qs = questions_for(q, args.mode)
    checks = []
    for char_end, secs in cps:
        status, parsed, raw, dsecs = decide_with_retry(key, state_for(q, full[:char_end], args.window), qs)
        ans = (parsed or {}).get("answers", {})
        checks.append({"char_end": char_end, "thinking_seconds_at": secs, "http_status": status,
                       "decision_seconds": dsecs,
                       "settled_probabilities": (ans.get("settled") or {}).get("probabilities"),
                       "settled_choice": (ans.get("settled") or {}).get("choice"),
                       "done_p": (ans.get("done") or {}).get("noul"),
                       "usage": (parsed or {}).get("usage"),
                       "error": None if status == 200 else raw[:500]})
    rec = {"question_id": qid, "gold": q["answer"], "trace": str(Path(trace_path).relative_to(ROOT)),
           "every_chars": args.every, "window_chars": args.window, "total_thinking_chars": total_chars,
           "questions_sent": qs, "checks": checks}
    out.write_text(json.dumps(rec, ensure_ascii=False) + "\n")
    errs = sum(1 for c in checks if c["http_status"] != 200)
    return f"{qid}: {len(checks)} checks, {errs} errors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="runs/pilot/MiMo-V2.6-Flash")
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--window", type=int, default=2500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--questions", default="data/pilot_questions.json")
    ap.add_argument("--mode", choices=["both", "choice"], default="both",
                    help="ask the choice and yes/no questions, or only the choice question")
    ap.add_argument("--out-root", default="runs/pilot")
    ap.add_argument("--retry-failed", action="store_true", help="re-send only the checks that failed earlier")
    args = ap.parse_args()

    qmap = {q["question_id"]: q for q in json.loads((ROOT / args.questions).read_text())["questions"]}
    traces = [p for p in sorted(glob.glob(str(ROOT / args.traces / "*.json"))) if not p.endswith(".error.json")]
    outdir = ROOT / args.out_root / "brake" / Path(args.traces).name
    outdir.mkdir(parents=True, exist_ok=True)
    key = gmi.clean_key()
    n_checks = sum(len(checkpoints(json.loads(Path(p).read_text())["reasoning_deltas"], args.every)[0])
                   for p in traces)
    print(f"{len(traces)} traces, {n_checks} checks planned -> {outdir.relative_to(ROOT)}")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for line in pool.map(lambda p: run_one(key, p, qmap, args, outdir), traces):
            print(line, flush=True)


if __name__ == "__main__":
    main()
