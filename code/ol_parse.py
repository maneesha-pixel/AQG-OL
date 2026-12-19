"""Parse OCR text of O/L Science Paper I (40 MCQs per year) into items."""
import re, json, glob, os, sys
BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ol_papers")
PAGES = {2017: range(1, 5), 2018: range(1, 6), 2019: range(1, 5), 2021: range(1, 5), 2022: range(1, 5)}
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "txt")
items = []
for y, pages in PAGES.items():
    text = "\n".join(open(f"{SRC}/{y}-{p:02d}.txt", encoding="utf-8").read() for p in pages)
    # drop the cover instructions block before question 1
    lines = text.splitlines(); cur = None; buf = {}; expect = 1
    for ln in lines:
        m = re.match(r"^[^\w(]{0,4}\s*(\d{1,2})\s*[.,]+\s+(.*)", ln)
        if m and int(m.group(1)) in (expect, expect + 1) and not re.match(r"^\s*\(", ln):
            cur = int(m.group(1)); buf[cur] = [m.group(2)]; expect = cur + 1; continue
        if cur is not None and not re.match(r"^\s*OL/20", ln): buf[cur].append(ln)
    for q in range(1, 41):
        t = " ".join(buf.get(q, [])).strip()
        t = re.sub(r"\[See page.*?\]|See page \w+|\*\s*\*\s*\*", " ", t)
        t = re.sub(r"\s+", " ", t)
        visual = bool(re.search(r"\b(figure|diagram|graph|shown|table|illustrat|circuit|set-?up)\b", t, re.I))
        items.append(dict(year=y, qno=q, text=t, found=bool(t), visual_dependent=visual))
json.dump(items, open(os.path.join(BASE, "ol_items.json"), "w"), indent=1)
for y in PAGES: 
    yi = [i for i in items if i["year"] == y]
    print(y, "found", sum(i["found"] for i in yi), "/40", "visual", sum(i["visual_dependent"] for i in yi), "missing", [i["qno"] for i in yi if not i["found"]])
