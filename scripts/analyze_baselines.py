"""Offline, exploratory comparisons on the original and low-effort traces."""
import json
import re
from bisect import bisect_left
from itertools import accumulate
from pathlib import Path

import analyze_full as full
import analyze_pilot as ap

ROOT = Path(__file__).resolve().parent.parent
CAPS = (512, 1024, 2048, 4096, 8192)
# Only the cue is case insensitive. Lowercase articles are not answer letters.
EXPLICIT = re.compile(
    r"(?i:\b(?:answer|choice|choose|pick|select|go with|settle on)\b"
    r"(?:\s+(?:is|would be|should be|must be|option|letter|the))*)"
    r"[\s:=*\-(]+([A-J])\b"
)
MENTION = re.compile(EXPLICIT.pattern + r"|(?i:\boption)\s*\(?([A-J])\b|\(([A-J])\)")


def latest(text, options, pattern=MENTION):
    return next((m.group(m.lastindex) for m in reversed(list(pattern.finditer(text)))
                 if m.group(m.lastindex) in options), None)


def policies(text, options, row, caps=CAPS):
    """Yield name, prediction, thinking tokens, check input tokens, early stop."""
    total = row["think_tokens"]
    natural = (row["final"], total, 0, False)
    yield "unrestricted", *natural
    for cap in caps:
        if total <= cap:
            yield f"cut_{cap}", *natural
            yield f"extract_{cap}", *natural
        else:
            # Proxy for token positions, using the same character ratio as the brake.
            prefix = text[:len(text) * cap // total]
            yield f"cut_{cap}", None, cap, 0, True
            yield f"extract_{cap}", latest(prefix, options), cap, 0, True

    for rule in ("explicit", "mention", "repeat"):
        prior = None
        for end in range(4000, len(text), 2000):
            start = end - (2000 if rule == "repeat" else 2500)
            letter = latest(text[start:end], options, EXPLICIT if rule == "explicit" else MENTION)
            if letter and (rule != "repeat" or letter == prior):
                offsets = row["chunk_ends"]
                received = offsets[bisect_left(offsets, end)]
                if received == len(text):
                    yield rule, *natural
                    break
                yield rule, letter, round(total * (received / len(text))), 0, True
                break
            prior = letter
        else:
            yield rule, *natural
    index, letter, tokens, checks, _ = ap.brake(row, .90, "choice")
    yield "nemotron", letter, tokens, checks, index is not None


def summarize(records):
    baseline = sum(p["full_tokens"] for p in records)
    tokens = sum(p["tokens"] for p in records)
    checks = sum(p["checks"] for p in records)
    cost = (tokens * full.THINK_PRICE + checks * ap.DECISION_PRICE) / 1e6
    return dict(n=len(records), correct=sum(p["answer"] == p["gold"] for p in records),
                blank=sum(p["answer"] is None for p in records), early=sum(p["early"] for p in records),
                gained=[p["qid"] for p in records if p["answer"] == p["gold"] != p["original"]],
                lost=[p["qid"] for p in records if p["original"] == p["gold"] != p["answer"]],
                tokens=tokens, checks=checks, cost_usd=round(cost, 6),
                saved_pct=round(100 * (1 - tokens / baseline), 1),
                net_pct=round(100 * (1 - cost * 1e6 / (baseline * full.THINK_PRICE)), 1))


def evaluate(folder, questions, reference):
    rows = ap.load(folder, "runs/full")
    assert len(rows) == len(questions) == len({r["qid"] for r in rows}) == 200
    # Match total thinking tokens without looking at the answer key.
    target = reference["think_tokens_brake"]
    def spend(cap):
        return sum(min(cap, r["think_tokens"]) for r in rows)
    lo, hi = 0, max(r["think_tokens"] for r in rows)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if spend(mid) < target:
            lo = mid
        else:
            hi = mid
    matched = min((lo, hi), key=lambda cap: abs(spend(cap) - target))
    by_rule = {}
    for row in rows:
        qid = row["qid"]
        trace = json.loads((ROOT / folder / f"{qid}.json").read_text())
        text = "".join(piece for _, piece in trace["reasoning_deltas"])
        row["chunk_ends"] = list(accumulate(len(piece) for _, piece in trace["reasoning_deltas"]))
        options = ap.LETTERS[:len(questions[qid]["options"])]
        assert questions[qid]["answer"] == row["gold"]
        for name, answer, tokens, checks, early in policies(text, options, row, sorted(set(CAPS + (matched,)))):
            assert answer is None or answer in options
            assert 0 <= tokens <= row["think_tokens"]
            by_rule.setdefault(name, []).append(dict(qid=qid, gold=row["gold"], original=row["final"],
                full_tokens=row["think_tokens"], answer=answer, tokens=tokens, checks=checks, early=early))
    ref = {p["qid"]: p for p in reference["per_question"]}
    for p in by_rule["nemotron"]:
        expected = ref[p["qid"]]
        assert (p["answer"], p["tokens"], p["early"]) == (
            expected["answer"], expected["think_tokens_used"], expected["early"])
    summary = {name: summarize(records) for name, records in by_rule.items()}
    assert summary["nemotron"]["checks"] == reference["check_tokens"]
    print(folder, "  correct blank stops gain loss   saved%   net%")
    for name, s in summary.items():
        print(f"{name:18} {s['correct']:4} {s['blank']:5} {s['early']:5} {len(s['gained']):4} "
              f"{len(s['lost']):4} {s['saved_pct']:8} {s['net_pct']:6}")
    return dict(matched_cap=matched, summary=summary, predictions=by_rule)


if __name__ == "__main__":
    ap.SCHEDULE.update(full.HEADLINE)
    questions = {q["question_id"]: q for q in json.loads(
        (ROOT / "data/full_questions.json").read_text())["questions"]}
    reference = json.loads((ROOT / "runs/full/analysis.json").read_text())
    results = {name: evaluate(folder, questions, reference[key]) for name, folder, key in
               [("standard", full.FULL, "headline"), ("low", full.LOW, "low_plus_brake")]}
    (ROOT / "runs/full/baselines.json").write_text(json.dumps(results, separators=(",", ":")) + "\n")
