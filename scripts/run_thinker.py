"""Pilot part 1: let a reasoning model think through each question once, saving every thinking delta with its time.

Each question's record goes to runs/pilot/<model-slug>[-<tag>]/<question_id>.json. Questions already recorded are
skipped, so the run can be resumed.

Run: python3 scripts/run_thinker.py [--model XiaomiMiMo/MiMo-V2.6-Flash] [--max-tokens 8000] [--workers 4]
                                    [--extra '{"reasoning_effort": "low"}'] [--tag low] [--limit N]
"""
import argparse
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gmi  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LETTERS = "ABCDEFGHIJ"


def prompt_for(q):
    opts = "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(q["options"]))
    return (f"{q['question'].strip()}\n\n{opts}\n\n"
            "Work it out, then give your final answer as the letter of the correct option only.")


def final_letter(content, n_options):
    allowed = LETTERS[:n_options]
    text = content.strip()
    m = re.fullmatch(rf"\(?([{allowed}])\)?\.?", text)
    if m:
        return m.group(1)
    # Prefer the last explicit final line over intermediate reasoning and variables.
    last = text.splitlines()[-1].strip() if text else ""
    last = last.replace("**", "").replace("__", "")
    marked = re.search(
        rf"(?:\\boxed\{{\s*(?:\\(?:text|mathrm)\{{)?|^(?i:(?:final\s+)?answer)\s*[:=]\s*)"
        rf"\(?([{allowed}])(?=[)}}.,:\s]|$)", last)
    if marked:
        return marked.group(1)
    hits = re.findall(rf"(?:(?i:answer)(?: is)?[:\s]*\(?|\*\*|^|\n)\(?([{allowed}])\)?(?=[\s.).*:]|$)", text)
    return hits[-1] if hits else None


SPENT = {"usd": 0.0}
LOCK = threading.Lock()


def cost_of(usage, args):
    u = usage or {}
    return (u.get("prompt_tokens", 0) * args.in_price + u.get("completion_tokens", 0) * args.out_price) / 1e6


def run_one(key, q, args, outdir):
    out = outdir / f"{q['question_id']}.json"
    if out.exists():
        with LOCK:
            SPENT["usd"] += cost_of(json.loads(out.read_text()).get("usage"), args)
        return f"{q['question_id']}: skipped (already recorded)"
    with LOCK:
        if args.budget and SPENT["usd"] >= args.budget:
            return f"{q['question_id']}: not sent (budget ${args.budget:.2f} reached)"
    body = {"model": args.model, "messages": [{"role": "user", "content": prompt_for(q)}],
            "max_tokens": args.max_tokens}
    body.update(json.loads(args.extra) if args.extra else {})
    started = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    res = gmi.stream_chat(key, body)
    letter = final_letter(res["content"], len(q["options"]))
    rec = {"question_id": q["question_id"], "category": q["category"], "gold": q["answer"],
           "model": args.model, "tag": args.tag, "sent_at_utc": started, "request_body": body,
           "final_letter": letter, "correct": letter == q["answer"], **res}
    if res["http_status"] == 200 and not res["error"]:
        out.write_text(json.dumps(rec, ensure_ascii=False) + "\n")
    else:
        (outdir / f"{q['question_id']}.error.json").write_text(json.dumps(rec, ensure_ascii=False) + "\n")
    u = res.get("usage") or {}
    with LOCK:
        SPENT["usd"] += cost_of(u, args)
    rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    return (f"{q['question_id']}: HTTP {res['http_status']} {res['total_seconds']:.1f}s "
            f"reasoning_tokens={rt} deltas={len(res['reasoning_deltas'])} finish={res['finish_reason']} "
            f"answer={letter} gold={q['answer']} {'OK' if letter == q['answer'] else 'WRONG'}"
            + (f" error={res['error'][:120]}" if res["error"] else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="XiaomiMiMo/MiMo-V2.6-Flash")
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--extra", default="", help="JSON merged into the request body")
    ap.add_argument("--tag", default="", help="suffix for the output folder, e.g. low")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--questions", default="data/pilot_questions.json")
    ap.add_argument("--out-root", default="runs/pilot")
    ap.add_argument("--budget", type=float, default=0.0, help="stop sending new questions after this many dollars")
    ap.add_argument("--in-price", type=float, default=0.14, help="$ per 1M prompt tokens")
    ap.add_argument("--out-price", type=float, default=0.28, help="$ per 1M completion tokens")
    args = ap.parse_args()

    qs = json.loads((ROOT / args.questions).read_text())["questions"]
    if args.limit:
        qs = qs[:args.limit]
    slug = args.model.split("/")[-1] + (f"-{args.tag}" if args.tag else "")
    outdir = ROOT / args.out_root / slug
    outdir.mkdir(parents=True, exist_ok=True)
    key = gmi.clean_key()
    print(f"{len(qs)} questions -> {outdir.relative_to(ROOT)} (model {args.model}, max_tokens {args.max_tokens})")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for line in pool.map(lambda q: run_one(key, q, args, outdir), qs):
            print(line, flush=True)
    print(f"estimated spend for this folder: ${SPENT['usd']:.4f}")


if __name__ == "__main__":
    main()
