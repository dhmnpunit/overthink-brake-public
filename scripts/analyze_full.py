"""Full-run analysis: the pre-registered result first (data/preregistered.json), then the comparisons.

Run: python3 scripts/analyze_full.py [--json runs/full/analysis.json]
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_pilot as ap_  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FULL = "runs/full/MiMo-V2.6-Flash"
LOW = "runs/full/MiMo-V2.6-Flash-low"
THINK_PRICE = 0.28
HEADLINE = {"start_chars": 3000, "stride": 2, "cost_factor": 1.0}


def low_effort(rows_full):
    low = {r["qid"]: r for r in ap_.load(LOW, "runs/full")}
    common = [r for r in rows_full if r["qid"] in low]
    return {
        "n": len(common),
        "right_full": sum(r["final"] == r["gold"] for r in common),
        "right_low": sum(low[r["qid"]]["final"] == r["gold"] for r in common),
        "think_tokens_full": sum(r["think_tokens"] for r in common),
        "think_tokens_low": sum(low[r["qid"]]["think_tokens"] for r in common),
        "seconds_full": round(sum(r["think_end_s"] for r in common), 1),
        "seconds_low": round(sum(low[r["qid"]]["think_end_s"] for r in common), 1),
    }


def accounting(rows):
    """Post-hoc diagnostics. Never truncate usage just because it exceeds the request."""
    over = [r for r in rows if r["completion"] > r["limit"]]
    def compact(group):
        result = ap_.summarize(group, .90, "choice", THINK_PRICE)
        result.pop("per_question")
        return result

    groups = {
        "all": rows,
        "within_request": [r for r in rows if r["completion"] <= r["limit"]],
        "normal_stop": [r for r in rows if r["finish"] == "stop"],
        "finish_present": [r for r in rows if r["finish"] is not None],
        "exclude_mirrored": [r for r in rows if not r["mirrored"]],
        "reported_reasoning": [r for r in rows if not r["think_tokens_estimated"]],
    }
    return {
        "rescored": [{"qid": r["qid"], "old": r["archived_final"], "new": r["final"]}
                     for r in rows if r["archived_final"] != r["final"]],
        "estimated": sum(r["think_tokens_estimated"] for r in rows),
        "missing_finish": [r["qid"] for r in rows if r["finish"] is None],
        "mirrored": [r["qid"] for r in rows if r["mirrored"]],
        "over_requested": [r["qid"] for r in over],
        "saved_by_over_requested": sum(r["think_tokens"] - ap_.brake(r, .90, "choice")[2] for r in over),
        "sensitivity": {label: compact(group) for label, group in groups.items() if group},
    }


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--json", default="")
    args = a.parse_args()

    rows = ap_.load(FULL, "runs/full")
    n = len(rows)
    toks = sorted((r["think_tokens"] for r in rows), reverse=True)
    print(f"{n} questions recorded; thinking tokens: median {statistics.median(toks):.0f}, "
          f"max {toks[0]}, total {sum(toks)}; estimated for {sum(r['think_tokens_estimated'] for r in rows)}")
    top5 = sum(toks[:5])
    print(f"the 5 longest runs hold {100 * top5 / sum(toks):.1f}% of all thinking tokens; "
          f"runs over 2,000 tokens: {sum(t > 2000 for t in toks)}; hit the cap (finish=length): "
          f"{sum(r['finish'] == 'length' for r in rows)}\n")

    ap_.SCHEDULE.update(HEADLINE)
    head = ap_.summarize(rows, 0.90, "choice", THINK_PRICE)
    print("PRE-REGISTERED RESULT (line 0.90, checks at 4,000, 6,000, ... characters, one choice question)")
    print(f"  right answers: {head['full_right']}/{n} without the brake, {head['brake_right']}/{n} with it")
    print(f"  stopped early: {head['stopped_early']} questions; early stops that changed the answer: "
          f"{head['early_stop_changed_answer']}")
    print(f"  thinking tokens: {head['think_tokens_full']} -> {head['think_tokens_brake']} "
          f"({head['thinking_saved_pct']}% saved); brake check tokens: {head['check_tokens']:.0f}")
    print(f"  cost: ${head['cost_full_usd']:.4f} -> ${head['cost_brake_usd']:.4f} ({head['net_saving_pct']}% net saved)")
    print(f"  thinking seconds: {head['thinking_seconds_full']} -> {head['thinking_seconds_brake']}")
    changed = [p for p in head["per_question"] if p["early"] and p["answer"] != p["model_final"]]
    for p in changed:
        verdict = ("better" if p["answer"] == p["gold"] else
                   "worse" if p["model_final"] == p["gold"] else "both wrong")
        print(f"    changed: q{p['qid']} brake {p['answer']} vs model {p['model_final']} (gold {p['gold']}): {verdict}")
    stops = sorted((p for p in head["per_question"] if p["early"]),
                   key=lambda p: p["think_tokens_full"] - p["think_tokens_used"], reverse=True)
    saved_total = sum(p["think_tokens_full"] - p["think_tokens_used"] for p in stops) or 1
    print("  biggest savings:")
    for p in stops[:5]:
        s = p["think_tokens_full"] - p["think_tokens_used"]
        print(f"    q{p['qid']}: {p['think_tokens_full']} -> {p['think_tokens_used']} tokens "
              f"({100 * s / saved_total:.0f}% of all tokens saved); answer {p['answer']}, gold {p['gold']}")

    print("\nOTHER LINES AND SCHEDULES (for the threshold table; not the headline)")
    print(f"{'schedule':<34}{'line':>5} {'right':>6} {'early':>6} {'think saved':>12} {'net $':>7}")
    others = []
    for name, sched in [("every ~300 tokens", {"start_chars": 0, "stride": 1, "cost_factor": 1.0}),
                        ("headline schedule", HEADLINE)]:
        ap_.SCHEDULE.update(sched)
        for t in (0.7, 0.8, 0.9, 0.95):
            s = ap_.summarize(rows, t, "choice", THINK_PRICE)
            s["schedule"] = name
            others.append(s)
            print(f"{name:<34}{t:>5.2f} {s['brake_right']:>6} {s['stopped_early']:>6} "
                  f"{s['thinking_saved_pct']:>11}% {s['net_saving_pct']:>6}%")

    lo = low_effort(rows)
    print(f"\nLOW-EFFORT BASELINE (same model, reasoning_effort low; {lo['n']} questions in both runs)")
    print(f"  right: {lo['right_full']} full vs {lo['right_low']} low")
    if lo["think_tokens_full"]:
        print(f"  thinking tokens: {lo['think_tokens_full']} -> {lo['think_tokens_low']} "
              f"({100 * (1 - lo['think_tokens_low'] / lo['think_tokens_full']):.1f}% saved)")
    print(f"  thinking seconds: {lo['seconds_full']} -> {lo['seconds_low']}")

    stacked = None
    if (ROOT / "runs/full/brake" / Path(LOW).name).exists():
        ap_.SCHEDULE.update(HEADLINE)
        stacked = ap_.summarize(ap_.load(LOW, "runs/full"), 0.90, "choice", THINK_PRICE)
        print("\nBRAKE ON TOP OF LOW EFFORT (the same low-effort runs, with and without the stop; headline settings)")
        print(f"  right: {stacked['full_right']} low effort alone, {stacked['brake_right']} with the brake")
        print(f"  thinking tokens: {stacked['think_tokens_full']} -> {stacked['think_tokens_brake']} "
              f"({stacked['thinking_saved_pct']}% saved); stopped early: {stacked['stopped_early']}; "
              f"changed answers: {stacked['early_stop_changed_answer']}")
        print(f"  cost: ${stacked['cost_full_usd']:.4f} -> ${stacked['cost_brake_usd']:.4f} "
              f"({stacked['net_saving_pct']}% net saved)")
        print(f"  thinking seconds: {stacked['thinking_seconds_full']} -> {stacked['thinking_seconds_brake']}")
        for p in stacked["per_question"]:
            if p["early"] and p["answer"] != p["model_final"]:
                v = ("better" if p["answer"] == p["gold"] else
                     "worse" if p["model_final"] == p["gold"] else "both wrong")
                print(f"    changed: q{p['qid']} brake {p['answer']} vs model {p['model_final']} (gold {p['gold']}): {v}")

    audit = {"standard": accounting(rows), "low": accounting(ap_.load(LOW, "runs/full"))}
    if args.json:
        (ROOT / args.json).write_text(json.dumps({"headline": head, "others": others, "low_effort": lo,
                                                  "low_plus_brake": stacked, "accounting": audit}, indent=2) + "\n")
        print(f"\nsaved {args.json}")


if __name__ == "__main__":
    main()
