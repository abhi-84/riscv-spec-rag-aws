"""Check golden.csv: evidence must appear on the cited page of the Docling cache."""
import csv, json, re
from pathlib import Path
import pypdfium2 as pdfium

def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())   # ignore case, spaces, punctuation and table pipes

def split(cell):
    return [x.strip() for x in cell.split(";")] if cell.strip() else []

problems = 0
for row in csv.DictReader(open("eval/golden.csv", encoding="utf-8")):
    if row["type"] == "unanswerable":
        continue                                  # nothing to find for these
    docs, pps, prs = split(row["doc"]), split(row["pdf_page"]), split(row["printed_page"])
    evs = [e.strip() for e in row["evidence"].split("||")]
    if not (len(docs) == len(pps) == len(prs) == len(evs)):
        print(f'{row["id"]:9} column counts differ: doc/pdf_page/printed_page/evidence'); problems += 1; continue
    for doc, pp, pr, ev in zip(docs, pps, prs, evs):
        pages = json.loads(Path("converted-md", doc.replace("/", "__") + ".json").read_text())
        pdf = pdfium.PdfDocument(Path("knowledge-base-riscv", doc))
        lo, _, hi = pp.partition("-")                 # "36-37" -> 36, 37; "36" -> 36, 36
        lo, hi = int(lo), int(hi or lo)
        lab = lambda n: pdf.get_page_label(n - 1) or str(n)
        label = lab(lo) if lo == hi else f"{lab(lo)}-{lab(hi)}"
        text = " ".join(pages[lo - 1:hi])             # evidence may span the range
        issues = []
        if label != pr:
            issues.append(f"printed_page {pr} != label {label}")
        if norm(ev) not in norm(text):     
            hits = [i + 1 for i, t in enumerate(pages) if norm(ev) in norm(t)]
            issues.append(f"evidence not on pdf page {pp}" + (f", found on {hits}" if hits else ", not found anywhere"))
        if issues:
            problems += 1
            print(f'{row["id"]:9} {doc:32} ' + " | ".join(issues))
print(f"\n{problems} problem(s)")
