"""Offline hybrid gating on saved checks. No inference or API client."""
import json

import analyze_baselines as base
from analyze_baselines import ROOT, ap, full

RULES = ("explicit", "mention", "repeat")


def replay(row, text, options, rule, agree=False):
    candidate = prior = None
    calls = failed = inputs = 0
    stop = None
    answer = row["final"]
    tokens = row["think_tokens"]
    checkpoints = ap.live_checks(row)
    assert [c["char_end"] for _, c in checkpoints] == list(range(4000, len(text), 2000))
    for _, check in checkpoints:
        end = check["char_end"]
        if rule != "nemotron":
            width = 2000 if rule == "repeat" else 2500
            pattern = base.EXPLICIT if rule == "explicit" else base.MENTION
            candidate = base.latest(text[end-width:end], options, pattern)
            triggered = candidate and (rule != "repeat" or candidate == prior)
            prior = candidate
            if not triggered:
                continue
        calls += 1
        inputs += (check.get("usage") or {}).get("input_tokens", 0)
        if check["http_status"] != 200:
            failed += 1
            continue
        letter, prob = ap.top_letter(check["settled_probabilities"])
        if prob >= .90 and letter and (not agree or letter == candidate) and check["received_chars"] < len(text):
            stop = end
            answer = letter
            tokens = ap.stop_tokens(row, check)
            break
    return dict(qid=row["qid"], gold=row["gold"], original=row["final"], full_tokens=row["think_tokens"],
                answer=answer, tokens=tokens, checks=inputs, calls=calls, failed=failed,
                early=stop is not None, stop_char=stop)


def evaluate(folder, questions, previous):
    records = {}
    for row in ap.load(folder, "runs/full"):
        qid = row["qid"]
        trace = json.loads((ROOT / folder / f"{qid}.json").read_text())
        text = "".join(chunk for _, chunk in trace["reasoning_deltas"])
        options = ap.LETTERS[:len(questions[qid]["options"])]
        for rule in ("nemotron", *RULES):
            for agree in ([False] if rule == "nemotron" else [False, True]):
                name = rule + ("_agree" if agree else "")
                result = replay(row, text, options, rule, agree)
                records.setdefault(name, []).append(result)
    reference = previous["predictions"]["nemotron"]
    assert len(reference) == len(records["nemotron"]) == 200
    for old, new in zip(reference, records["nemotron"]):
        assert all(new[key] == value for key, value in old.items())
    print(folder, "  right calls fails early lost saved% net%")
    summary = {}
    for name, rows in records.items():
        s = base.summarize(rows)
        s.update(calls=sum(p["calls"] for p in rows), failed=sum(p["failed"] for p in rows))
        summary[name] = s
        print(f"{name:16} {s['correct']:5} {s['calls']:5} {s['failed']:4} {s['early']:5} "
              f"{len(s['lost']):4} {s['saved_pct']:6} {s['net_pct']:6}", s["gained"], s["lost"])
    return dict(summary=summary, predictions=records)


if __name__ == "__main__":
    ap.SCHEDULE.update(full.HEADLINE)
    questions = {q["question_id"]: q for q in json.loads(
        (ROOT / "data/full_questions.json").read_text())["questions"]}
    previous = json.loads((ROOT / "runs/full/baselines.json").read_text())
    results = {name: evaluate(folder, questions, previous[name])
               for name, folder in [("standard", full.FULL), ("low", full.LOW)]}
    (ROOT / "runs/full/hybrid.json").write_text(json.dumps(results, indent=2) + "\n")
