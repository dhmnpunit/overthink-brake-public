"""Pilot part 3: apply the brake at several thresholds to the recorded checks, and compare with thinking to the end.

Savings are counted on thinking tokens only (the answer text after thinking is left out on both sides), and the
brake's own check tokens are paid for. A check is assumed to run alongside the thinking: the stop happens when the
check's reply arrives.

Run: python3 scripts/analyze_pilot.py --traces runs/pilot/MiMo-V2.6-Flash [--think-price 0.28] [--json out.json]
"""
import argparse
import glob
import json
from pathlib import Path
from bisect import bisect_right
from itertools import accumulate

from run_thinker import final_letter

ROOT = Path(__file__).resolve().parent.parent
DECISION_PRICE = 0.05  # $ per 1M input tokens, GMI model list
LETTERS = "ABCDEFGHIJ"


def load(traces, brake_root="runs/pilot"):
    source = "pilot" if Path(brake_root).name == "pilot" else "full"
    questions = json.loads((ROOT / "data" / f"{source}_questions.json").read_text())["questions"]
    counts = {q["question_id"]: len(q["options"]) for q in questions}
    rows = []
    bdir = ROOT / brake_root / "brake" / Path(traces).name
    for p in sorted(glob.glob(str(ROOT / traces / "*.json"))):
        if p.endswith(".error.json"):
            continue
        tr = json.loads(Path(p).read_text())
        bpath = bdir / f"{tr['question_id']}.json"
        br = json.loads(bpath.read_text()) if bpath.exists() else {"checks": []}
        u = tr.get("usage") or {}
        rchars = sum(len(d[1]) for d in tr["reasoning_deltas"])
        cchars = len(tr["content"])
        rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if rt is None or (rt == 0 and rchars > 0):  # missing, or reported as 0 on runs the server cut off
            # estimate the thinking share of completion tokens by characters
            comp = u.get("completion_tokens") or 0
            rt = round(comp * rchars / (rchars + cchars)) if rchars + cchars else 0
            est = True
        else:
            est = False
        end_t = tr["reasoning_deltas"][-1][0] if tr["reasoning_deltas"] else 0.0
        times = [t for t, _ in tr["reasoning_deltas"]]
        offsets = [0, *accumulate(len(piece) for _, piece in tr["reasoning_deltas"])]
        if times != sorted(times):
            raise ValueError(f"Unordered stream in {p}")
        for check in br["checks"]:
            # A decision sees only the prefix. Charge all chunks received by its reply,
            # including any part of the triggering chunk beyond the checkpoint.
            reply = check["thinking_seconds_at"] + check["decision_seconds"]
            check["received_chars"] = offsets[bisect_right(times, reply)]
        answer = final_letter(tr["content"], counts[tr["question_id"]])
        rows.append({"qid": tr["question_id"], "gold": tr["gold"], "final": answer,
                     "archived_final": tr["final_letter"], "completion": u["completion_tokens"],
                     "limit": tr["request_body"]["max_tokens"],
                     "mirrored": bool(cchars and tr["content"] == "".join(d[1] for d in tr["reasoning_deltas"])),
                     "finish": tr["finish_reason"], "think_tokens": rt, "think_tokens_estimated": est,
                     "think_chars": rchars, "think_end_s": end_t, "checks": br["checks"]})
    return rows


def top_letter(probs):
    if not probs:
        return None, 0.0
    best = max((k for k in probs if k in LETTERS), key=lambda k: probs[k], default=None)
    return best, (probs[best] if best else 0.0)


SCHEDULE = {"start_chars": 0, "stride": 1, "cost_factor": 1.0}


def live_checks(row):
    """Checks a live brake would actually send: not the one at the very end of thinking (the stream is over by then),
    none before start_chars, and only every `stride`-th recorded checkpoint."""
    out = []
    for i, c in enumerate(row["checks"]):
        if c["char_end"] >= row["think_chars"]:
            continue
        if c["char_end"] < SCHEDULE["start_chars"]:
            continue
        if (c["char_end"] // row.get("every", 1000)) % SCHEDULE["stride"]:
            continue
        out.append((i, c))
    return out


def stop_tokens(row, check):
    received = check["received_chars"]
    if not check["char_end"] <= received <= row["think_chars"]:
        raise ValueError("Inconsistent checkpoint and received character counts")
    return round(row["think_tokens"] * (received / row["think_chars"]))


def brake(row, t, rule):
    """Return (stopped_index or None, answer, think_tokens_used, check_tokens, stop_time_s)."""
    used_checks = 0
    for i, c in live_checks(row):
        used_checks += (c.get("usage") or {}).get("input_tokens", 0) * SCHEDULE["cost_factor"]
        letter, p = top_letter(c.get("settled_probabilities"))
        fire = p >= t if rule == "choice" else ((c.get("done_p") or 0) >= t and letter is not None)
        if fire and letter and c["received_chars"] < row["think_chars"]:
            return (i, letter, stop_tokens(row, c), used_checks,
                    c["thinking_seconds_at"] + c["decision_seconds"])
    return None, row["final"], row["think_tokens"], used_checks, row["think_end_s"]


def summarize(rows, t, rule, think_price):
    n = len(rows)
    full_right = sum(r["final"] == r["gold"] for r in rows)
    out = {"threshold": t, "rule": rule, "n": n, "full_right": full_right}
    b_right = early = early_wrong_changed = 0
    tok_full = tok_brake = chk_tok = 0
    t_full = t_brake = 0.0
    per = []
    for r in rows:
        i, ans, used, ctok, stop_s = brake(r, t, rule)
        is_early = i is not None and r["checks"][i]["char_end"] < r["think_chars"]
        early += is_early
        b_right += ans == r["gold"]
        if is_early and ans != r["final"]:
            early_wrong_changed += 1
        tok_full += r["think_tokens"]
        tok_brake += used
        chk_tok += ctok
        t_full += r["think_end_s"]
        t_brake += min(stop_s, r["think_end_s"]) if is_early else r["think_end_s"]
        per.append({"qid": r["qid"], "stop_check": None if i is None else i + 1, "early": is_early, "answer": ans,
                    "model_final": r["final"], "gold": r["gold"], "think_tokens_used": used,
                    "think_tokens_full": r["think_tokens"], "estimated": r["think_tokens_estimated"],
                    "completion_tokens": r["completion"], "requested_max": r["limit"],
                    "over_requested": r["completion"] > r["limit"], "mirrored": r["mirrored"],
                    "finish": r["finish"], "check_input_tokens": ctok,
                    "checkpoint_chars": r["checks"][i]["char_end"] if is_early else None,
                    "received_chars": r["checks"][i]["received_chars"] if is_early else r["think_chars"]})
    cost_full = tok_full * think_price / 1e6
    cost_brake = tok_brake * think_price / 1e6 + chk_tok * DECISION_PRICE / 1e6
    out.update({"brake_right": b_right, "stopped_early": early, "early_stop_changed_answer": early_wrong_changed,
                "think_tokens_full": tok_full, "think_tokens_brake": tok_brake, "check_tokens": chk_tok,
                "thinking_saved_pct": round(100 * (1 - tok_brake / tok_full), 1) if tok_full else 0,
                "cost_full_usd": round(cost_full, 5), "cost_brake_usd": round(cost_brake, 5),
                "net_saving_pct": round(100 * (1 - cost_brake / cost_full), 1) if cost_full else 0,
                "thinking_seconds_full": round(t_full, 1), "thinking_seconds_brake": round(t_brake, 1),
                "per_question": per})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="runs/pilot/MiMo-V2.6-Flash")
    ap.add_argument("--think-price", type=float, default=0.28, help="$ per 1M output tokens of the thinking model")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    rows = load(args.traces)
    results = []
    print(f"{len(rows)} questions; thinking tokens estimated for "
          f"{sum(r['think_tokens_estimated'] for r in rows)} (no reasoning count in usage)")
    schedules = [
        ("every check (as recorded)", 0, 1, 1.0),
        ("every 2nd check", 0, 2, 1.0),
        ("start after 3,000 chars", 3000, 1, 1.0),
        ("start 3,000, every 2nd", 3000, 2, 1.0),
        ("start 3,000, every 2nd, one question*", 3000, 2, 0.5),
    ]
    for name, start, stride, factor in schedules:
        SCHEDULE.update(start_chars=start, stride=stride, cost_factor=factor)
        print(f"\nSchedule: {name}")
        print(f"{'rule':<7}{'line':>5} {'right full→brake':>17} {'stopped early':>14} {'thinking saved':>15} "
              f"{'net $ saved':>12} {'secs full→brake':>17}")
        for rule in ("choice", "done"):
            for t in (0.7, 0.8, 0.9, 0.95):
                s = summarize(rows, t, rule, args.think_price)
                s["schedule"] = name
                results.append(s)
                print(f"{rule:<7}{t:>5.2f} {s['full_right']:>8}→{s['brake_right']:<8} {s['stopped_early']:>14} "
                      f"{s['thinking_saved_pct']:>14}% {s['net_saving_pct']:>11}% "
                      f"{s['thinking_seconds_full']:>8}→{s['thinking_seconds_brake']:<8}")
    print("\n* 'one question' halves the recorded check tokens as an estimate of asking only the choice question;"
          " not measured.")
    if args.json:
        Path(ROOT / args.json).write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nsaved {args.json}")


if __name__ == "__main__":
    main()
