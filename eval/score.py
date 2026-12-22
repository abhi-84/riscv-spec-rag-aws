"""Score a run. Pass A: retrieval metrics + review sheet. Pass B: your correct/faithful scores."""
import csv, json, statistics, sys
from pathlib import Path

PREFIX = "knowledge-base-riscv/"
run = Path(sys.argv[1])                                    # e.g. eval/results/baseline_20261220.jsonl
gold = {r["id"]: r for r in csv.DictReader(open("eval/golden.csv", encoding="utf-8"))}
recs = [json.loads(line) for line in run.open(encoding="utf-8")]
review = run.with_name(f"review_{run.stem}.csv")          # you fill this in (git-ignored folder)
notes = run.with_name(f"review_{run.stem}.md")            # answers + chunks to read while scoring
scores = Path("eval/scores", f"{run.stem}.csv")           # scores only, no spec text: committed
mean = lambda xs: round(statistics.mean(xs), 3)

def want(rec):                                             # expected PDF(s) for this question
    return [d.strip() for d in gold[rec["id"]]["doc"].split(";")]

def got(rec):                                              # retrieved chunk sources, in rank order
    return [(c["source"] or "").removeprefix(PREFIX) for c in rec.get("chunks", [])]

def doc_recall(rec, k):                                    # share of expected PDFs in the top k (multi: 0, 0.5 or 1)
    top = set(got(rec)[:k])
    return sum(d in top for d in want(rec)) / len(want(rec))

def rr(rec):                                               # 1/rank of the first chunk from an expected PDF
    return next((1 / i for i, d in enumerate(got(rec), 1) if d in want(rec)), 0.0)

ans = [r for r in recs if gold[r["id"]]["type"] != "unanswerable" and "chunks" in r]
print(f"{run.name}: {len(recs)} questions, {len(ans)} answerable")
for k in (1, 3):
    print(f"doc-recall@{k}: {mean([doc_recall(r, k) for r in ans])}")
print(f"MRR (doc):    {mean([rr(r) for r in ans])}")
for key in ("retrieve_s", "generate_s"):
    xs = sorted(r[key] for r in recs if key in r)
    print(f"{key}: median {statistics.median(xs)}  p95 {xs[int(0.95 * (len(xs) - 1))]}")

if not review.exists():                                    # PASS A: write the sheet and the reading file
    with review.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "type", "question", "key_facts", "correct", "faithful", "note"])
        for r in recs:
            g = gold[r["id"]]
            w.writerow([r["id"], g["type"], g["question"], g["key_facts"], "", "", ""])
    with notes.open("w", encoding="utf-8") as f:
        for r in recs:
            g = gold[r["id"]]
            f.write(f"# {r['id']} ({g['type']})\n\nQ: {g['question']}\n\nExpected: {g['expected_answer']}\n\n"
                    f"ANSWER:\n{r.get('answer', r.get('error'))}\n\n")
            for c in r.get("chunks", []):
                f.write(f"--- chunk {c['rank']}: {c['source']} pages {c['pages']}\n{c['text']}\n\n")
    print(f"\nNext: fill 'correct' and 'faithful' in {review} (read {notes}), then run again.")
else:                                                      # PASS B: summarise your scores
    rows = list(csv.DictReader(review.open(encoding="utf-8")))
    done = [x for x in rows if x["correct"].strip() and x["faithful"].strip()]
    print(f"\nscored {len(done)}/{len(rows)}")
    for t in ("single", "multi", "unanswerable", "all"):
        sel = [x for x in done if t == "all" or x["type"] == t]
        if sel:
            print(f"{t:12} correct {mean([int(x['correct']) for x in sel])}  "
                  f"faithful {mean([int(x['faithful']) / 2 for x in sel])}  (n={len(sel)})")
    scores.parent.mkdir(exist_ok=True)
    with scores.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "correct", "faithful", "note"])
        for x in rows:
            w.writerow([x["id"], x["correct"], x["faithful"], x["note"]])
    print("saved", scores)
