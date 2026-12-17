"""Pick pilot questions from MMLU-Pro (TIGER-Lab/MMLU-Pro, MIT licence) at random with a fixed seed.

Uses Hugging Face's public datasets-server API (no key, no extra packages). The rule is fixed before seeing any
question: N per category from the test split, chosen by seeded random row offsets.

Run: python3 scripts/pick_questions.py [--per-category 10] [--seed 20261218] [--out data/pilot_questions.json]
"""
import argparse
import json
import random
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://datasets-server.huggingface.co"
DATASET = "TIGER-Lab/MMLU-Pro"
CATEGORIES = ["math", "physics"]
UA = {"User-Agent": "overthink-brake/0.1"}


def get(path, params):
    url = f"{API}/{path}?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.loads(r.read().decode())
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-category", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--out", default="data/pilot_questions.json")
    ap.add_argument("--exclude", default="", help="a questions file whose questions must not be picked again")
    a = ap.parse_args()

    excluded = set()
    if a.exclude:
        prev = json.loads((Path(__file__).resolve().parent.parent / a.exclude).read_text())["questions"]
        excluded = {(q["category"], q["filter_offset"]) for q in prev}

    rng = random.Random(a.seed)
    picked = []
    for cat in CATEGORIES:
        where = f"\"category\"='{cat}'"
        first = get("filter", {"dataset": DATASET, "config": "default", "split": "test", "where": where,
                               "offset": 0, "length": 1})
        total = first["num_rows_total"]
        candidates = [o for o in range(total) if (cat, o) not in excluded]
        offsets = sorted(rng.sample(candidates, a.per_category))
        pages = {}
        for off in offsets:
            page = off // 100
            if page not in pages:  # fetch in pages of 100 rows instead of one request per question
                rows = get("filter", {"dataset": DATASET, "config": "default", "split": "test", "where": where,
                                      "offset": page * 100, "length": 100})["rows"]
                pages[page] = [r["row"] for r in rows]
            row = pages[page][off - page * 100]
            picked.append({
                "question_id": row["question_id"],
                "category": row["category"],
                "src": row.get("src"),
                "question": row["question"],
                "options": row["options"],
                "answer": row["answer"],
                "answer_index": row["answer_index"],
                "filter_offset": off,
                "category_total": total,
            })
        print(f"{cat}: {total} questions in the test split; picked offsets {offsets}")

    out = Path(__file__).resolve().parent.parent / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"dataset": DATASET, "licence": "MIT", "split": "test", "seed": a.seed,
                               "rule": f"{a.per_category} per category from {CATEGORIES}, seeded random offsets"
                                       + (f", excluding the questions in {a.exclude}" if a.exclude else ""),
                               "questions": picked}, indent=2, ensure_ascii=False) + "\n")
    print(f"saved {len(picked)} questions to {a.out}")


if __name__ == "__main__":
    main()
