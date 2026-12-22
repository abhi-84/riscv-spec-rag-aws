"""Run the golden set through the legacy pipeline; save answers + retrieved chunks (step 1 baseline)."""
import csv, json, sys, time
from datetime import date
from pathlib import Path

from app.config import get_settings
from app.rag import generation as g
from app.rag.retrieval import fetch_context

LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None        # e.g. 2 for a smoke test
s = get_settings()
rows = list(csv.DictReader(open("eval/golden.csv", encoding="utf-8")))[:LIMIT]
out = Path("eval/results", f"baseline_{date.today():%Y%m%d}.jsonl")
out.parent.mkdir(exist_ok=True)

with out.open("w", encoding="utf-8") as f:
    for row in rows:
        rec = {"id": row["id"], "question": row["question"], "pipeline": "legacy",
               "chat_model": s.chat_model, "embedding_model": s.embedding_model, "final_k": s.final_k}
        try:
            t0 = time.perf_counter()
            chunks = fetch_context(row["question"])                   # embed + vector search + LLM rerank, once
            t1 = time.perf_counter()
            rec["answer"] = g._generate(g.make_rag_messages(row["question"], [], chunks))   # same chunks
            t2 = time.perf_counter()
            rec["retrieve_s"], rec["generate_s"] = round(t1 - t0, 2), round(t2 - t1, 2)
            rec["chunks"] = [{"rank": i + 1, "source": c.metadata.get("source"),
                              "pages": c.metadata.get("pages"),
                              "text": getattr(c, "page_content", "")} for i, c in enumerate(chunks)]
        except Exception as e:                                        # one failure must not stop the run
            rec["error"] = repr(e)
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(row["id"], "ERROR" if "error" in rec else f'{rec["retrieve_s"]}s + {rec["generate_s"]}s')
print("saved", out)
