"""Build demo/index.html: a standalone page that replays real recorded runs.

Replay timing, excerpts, brake checks and aggregate results come from runs/full and
runs/full/analysis.json. Open demo/index.html in a browser; it needs no server and no key.
Run: python3 scripts/build_demo.py
"""
import base64
import json
from bisect import bisect_right
from itertools import accumulate
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_brake import state_for
import analyze_pilot as ap_  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = {"": "MiMo-V2.6-Flash", "low": "MiMo-V2.6-Flash-low"}
LETTERS = "ABCDEFGHIJ"
HEADLINE_LINE = 0.90

# Chosen to show the range honestly: big saves with the right answer kept, a run the server cut off, a run that is
# wrong either way, the brake's one right-to-wrong mistake, and a short run where the brake never acts.
CASES = [
    (9594, "Same answer, 70% less thinking", ""),
    (8011, "Cut off after 10 minutes", ""),
    (9285, "Settled early, kept checking", ""),
    (8109, "Wrong either way", ""),
    (9229, "Where the brake got it wrong", "low"),
    (8836, "Short think, brake stays out", ""),
    (9974, "A question mistaken for an answer", ""),
]


SUP = str.maketrans("0123456789-+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺")


def plain(tex):
    """Turn simple LaTeX in option and question text into readable plain text."""
    t = re.sub(r"\^\{?\\circ\}?", "°", tex)
    t = re.sub(r"\\(?:mathrm|text|mathbf|operatorname)\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\^\{([-+0-9]+)\}", lambda m: m.group(1).translate(SUP), t)
    t = re.sub(r"\^([-+]?[0-9])", lambda m: m.group(1).translate(SUP), t)
    t = (t.replace("\\times", "×").replace("\\cdot", "·").replace("\\approx", "≈").replace("\\circ", "°")
          .replace("\\pi", "π").replace("\\mu", "µ").replace("\\%", "%").replace("~", " ").replace("$", ""))
    t = re.sub(r"\\[a-zA-Z]+", "", t)
    t = t.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", t).strip()


def headline_schedule(check, total_chars):
    return check["char"] >= 3000 and check["char"] % 2000 == 0 and check["char"] < total_chars


def quote_before(text, end, letter, option):
    """The latest sentence before `end` where the thinking names `letter` (or the option's number), verbatim.
    Returns (sentence, char position) or (None, None)."""
    head = text[:end]
    pats = [rf"(?i)\b(?:answer|option|choice)\b[^.\n]{{0,40}}\b\(?{letter}\)?(?![a-z])", rf"\({letter}\)",
            rf"(?<![A-Za-z]){letter}\)"]
    best = max((m.start() for pat in pats for m in re.finditer(pat, head)), default=-1)
    num = re.sub(r"[^0-9.]", "", option)[:6]
    if best < 0 and len(num) >= 3:
        best = head.rfind(num)
    if best < 0:
        return None, None
    start = max(head.rfind(". ", 0, best), head.rfind("\n", 0, best)) + 1
    ends = [x for x in (head.find(". ", best), head.find("\n", best)) if x != -1]
    stop = min(ends) + 1 if ends else len(head)
    return re.sub(r"\s+", " ", head[start:stop]).strip()[:320], best


def time_at(deltas, char_pos):
    total = 0
    for t, piece in deltas:
        total += len(piece)
        if total >= char_pos:
            return t
    return deltas[-1][0] if deltas else 0.0


def excerpts(text, times, offsets):
    """Keep short recorded passages for the player, timed to the last word."""
    parts = []
    for match in re.finditer(r"[^\n]+", text):
        line = match.group().strip()
        if 20 <= len(line) <= 118 and line[-1] in ".?!:":
            parts.append([times[bisect_right(offsets, match.end() - 1) - 1], line])
    if not parts:
        return []
    # Prefer conversational passages over equations in each playback interval.
    selected = []
    for i in range(1, 9):
        group = [p for p in parts if (i-1)*times[-1]/8 < p[0] <= i*times[-1]/8]
        if group:
            selected.append(max(group, key=lambda p: sum(c.isalpha() for c in p[1]) / (40+len(p[1]))))
    if selected and selected[0][0] > times[-1] * .1:
        opening = re.match(r"[^.\n]{5,90}[.]", text)
        if opening:
            selected.insert(0, [times[bisect_right(offsets, opening.end()-1)-1], opening.group()])
    return selected


def challenges(questions, rows, reference):
    """Use fresh examples outside the seven replays, with no look-ahead in each window."""
    rounds = []
    for qid in (7749, 9080, 10057):
        row, q = rows[qid], questions[qid]
        trace = json.loads((ROOT / "runs/full" / RUNS[""] / f"{qid}.json").read_text())
        text = "".join(chunk for _, chunk in trace["reasoning_deltas"])
        steps = []
        for check in row["checks"]:
            end = check["char_end"]
            if end < 4000 or end % 2000 or check["received_chars"] >= len(text):
                continue
            assert check["http_status"] == 200
            steps.append(dict(end=end, window=text[end-2500:end], tokens=ap_.stop_tokens(row, check)))
        result = next(p for p in reference if p["qid"] == qid)
        assert steps and result["early"] and any(s["end"] == result["checkpoint_chars"] for s in steps)
        question = plain(q["question"]).replace("acompressionalwave", "a compressional wave").replace("1b/in²", "lb/in²")
        rounds.append(dict(qid=qid, question=question, options=[plain(x) for x in q["options"]],
                           steps=steps, result=result))
    return rounds


def main():
    qmap = {q["question_id"]: q for q in json.loads((ROOT / "data/full_questions.json").read_text())["questions"]}
    rows = {v: {r["qid"]: r for r in ap_.load(f"runs/full/{name}", "runs/full")} for v, name in RUNS.items()}
    cases = []
    for qid, label, variant in CASES:
        name = RUNS[variant]
        q, row = qmap[qid], rows[variant][qid]
        tr = json.loads((ROOT / "runs/full" / name / f"{qid}.json").read_text())
        text = "".join(d[1] for d in tr["reasoning_deltas"])
        tpc = row["think_tokens"] / max(1, len(text))
        checks, stop = [], None
        for c in row["checks"]:
            pr = c.get("settled_probabilities") or {}
            if c["http_status"] != 200 or not pr:
                continue
            top = max((k for k in pr if k != "not_yet"), key=lambda k: pr[k])
            ck = {"tok": ap_.stop_tokens(row, c), "char": c["char_end"], "t": c["thinking_seconds_at"],
                  "dt": c["decision_seconds"], "top": top, "p": pr[top],
                  "not_yet": pr.get("not_yet", 0), "inputs": c["usage"]["input_tokens"]}
            ck["scheduled"] = headline_schedule(ck, len(text))
            if ck["scheduled"] and stop is None:
                ck["state"] = state_for(q, text[:c["char_end"]], 2500)
                if ck["p"] >= HEADLINE_LINE and c["received_chars"] < len(text):
                    stop = ck
                checks.append(ck)
        # Sample recorded chunk times at 0.5% intervals for a compact offline player.
        deltas = tr["reasoning_deltas"]
        times = [d[0] for d in deltas]
        offsets = [0, *accumulate(len(d[1]) for d in deltas)]
        samples = [round(offsets[bisect_right(times, row["think_end_s"] * (i / 200))] * tpc)
                   for i in range(201)]
        passages = excerpts(text, times, offsets)
        if qid == 9594:
            # Follow the actual back-and-forth between E and B in the opening run.
            passages = []
            for phrase in [
                "We need the diffusion coefficient estimate from kinetic theory:",
                "Hmm, but then the answer would be 0.318 nm², option E.",
                "Hmm, both B and E are plausible within rounding. Need to decide.",
                "If textbook uses both →0.318 (E).",
                "OK so E matches to 4 sig figs essentially (0.3178 vs 0.318).",
                "Therefore the answer is E (0.318 nm²), assuming mean speed.",
                "Hmm, but let's double check by considering whether the problem wants σ or d.",
                "I'll go with E.",
            ]:
                end = text.index(phrase) + len(phrase)
                passages.append([time_at(deltas, end), phrase])
        if qid == 9974:
            phrase = "could it be that the answer is B (0.851)?"
            at = time_at(deltas, text.index(phrase) + len(phrase))
            passages = [p for p in passages if not at <= p[0] < at + 24]
            passages.append([at, phrase])
            passages.sort()
        cases.append({
            "passages": passages,
            "samples": samples, "options": [plain(o) for o in q["options"]],
            "qid": qid, "label": label, "variant": variant, "category": q["category"],
            "question": plain(q["question"]).replace("4500 A^°", "4500 Å"), "gold": q["answer"],
            "gold_text": plain(q["options"][LETTERS.index(q["answer"])]),
            "model_final": row["final"], "finish": tr["finish_reason"],
            "think_tokens": row["think_tokens"], "think_end_s": row["think_end_s"],
            "sent_at_utc": tr["sent_at_utc"], "checks": checks,
            "stop": stop and {"tok": stop["tok"], "t": stop["t"] + stop["dt"], "answer": stop["top"],
                              "p": stop["p"]},
        })
        if stop:
            qt, qpos = quote_before(text, stop["char"], stop["top"], q["options"][LETTERS.index(stop["top"])])
            cases[-1]["quote"] = qt
            cases[-1]["quote_t"] = round(time_at(tr["reasoning_deltas"], qpos), 1) if qt else None
        else:
            cases[-1]["quote"] = cases[-1]["quote_t"] = None
    analysis = json.loads((ROOT / "runs/full/analysis.json").read_text())
    per_q = analysis["headline"]["per_question"]
    for case in cases:
        key = "low_plus_brake" if case["variant"] else "headline"
        result = next(p for p in analysis[key]["per_question"] if p["qid"] == case["qid"])
        stop = case["stop"] or {}
        assert stop.get("tok", case["think_tokens"]) == result["think_tokens_used"]
        assert stop.get("answer", case["model_final"]) == result["answer"]
    for k in ("headline", "low_plus_brake"):
        if analysis.get(k):
            analysis[k].pop("per_question", None)
    analysis["others"] = [{k: v for k, v in o.items() if k != "per_question"}
                          for o in analysis["others"] if o["schedule"] == "headline schedule"]
    data = {"cases": cases, "overall": analysis, "per_question": per_q,
            "models": {"thinker": "XiaomiMiMo/MiMo-V2.6-Flash", "brake": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"},
            "prices": {"think_out_per_m": 0.28, "decision_in_per_m": 0.05}, "line": HEADLINE_LINE}
    # Keep the exploratory comparisons separate from the primary threshold sweep.
    baselines = json.loads((ROOT / "runs/full/baselines.json").read_text())
    hybrid = json.loads((ROOT / "runs/full/hybrid.json").read_text())
    data["rounds"] = challenges(qmap, rows[""], per_q)
    data["comparison"] = {}
    for mode in ("standard", "low"):
        b, h = baselines[mode], hybrid[mode]
        data["comparison"][mode] = [
            [label, row["correct"], row.get("calls", 0), row["saved_pct"], row["net_pct"]]
            for label, row in [
                ("MiMo alone", b["summary"]["unrestricted"]),
                ("Matched cap + extraction", b["summary"]["extract_" + str(b["matched_cap"])]),
                ("Explicit answer rule", b["summary"]["explicit"]),
                ("Nemotron", h["summary"]["nemotron"]),
                ("Hybrid", h["summary"]["mention"]),
            ]
        ]
    tpl = (ROOT / "demo/template.html").read_text()
    font = base64.b64encode((ROOT / "demo/ibm-plex-sans.woff2").read_bytes()).decode()
    license_text = (ROOT / "demo/OFL.txt").read_text()
    tpl = tpl.replace("__FONT__", font).replace("__OFL__", license_text)
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = tpl.replace("/*__DATA__*/null", blob)
    (ROOT / "demo/index.html").write_text(page)
    print(f"wrote demo/index.html ({len(page) / 1024:.0f} KB) with {len(cases)} recorded cases")
    for c in cases:
        print(f"  {c['qid']}: stop {c['stop']} | quote at {c['quote_t']} s: {c['quote'][:90] if c['quote'] else None!r}")


if __name__ == "__main__":
    main()
