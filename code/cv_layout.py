"""Image-based detection of figures and tables in O/L Science Paper I scans, and assignment to questions.

Pipeline per page (300 dpi greyscale):
  1. Otsu binarisation (inverted).
  2. Text mask from Tesseract word boxes (LSTM engine), dilated.
  3. Non-text ink = ink minus text mask; morphological closing; connected components -> figure candidates.
  4. Ruled tables: horizontal and vertical line maps by morphological opening; their union -> table candidates.
  5. Question anchors: question numbers detected at the left margin by Tesseract; each region is assigned
     to the question whose vertical span contains the region centre.
Outputs: out/cv_regions.json, out/cv_item_flags.csv and overlay images (out/overlay/*.jpg).
"""
import json, os, re, sys
import cv2, numpy as np, pandas as pd, pytesseract

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.environ.get("OL_IMG", os.path.join(ROOT, "data", "ol_papers", "img")); OUT = os.environ.get("OL_OUT", os.path.join(ROOT, "results", "rerun"))
PAGES = {2017: range(1, 5), 2018: range(1, 6), 2019: range(1, 5), 2021: range(1, 5), 2022: range(1, 5)}
os.makedirs(f"{OUT}/overlay", exist_ok=True); os.makedirs(f"{OUT}/crops", exist_ok=True)

def page_analysis(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE); H, W = g.shape
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    d = pytesseract.image_to_data(g, config="--psm 6", output_type=pytesseract.Output.DICT)
    tmask = np.zeros_like(bw); words = []
    for i, t in enumerate(d["text"]):
        t = t.strip(); c = float(d["conf"][i])
        if not t: continue
        x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        words.append((t, x, y, w, h, c))
        if c > 60 and h < 0.022 * H and re.search(r"[A-Za-z0-9]", t):
            cv2.rectangle(tmask, (x - 4, y - 4), (x + w + 4, y + h + 4), 255, -1)
    # ruled lines (tables)
    hl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (int(0.06 * W), 1)))
    vl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(0.02 * H))))
    grid = cv2.dilate(cv2.bitwise_or(hl, vl), np.ones((9, 9), np.uint8))
    tables = []
    n, lab, st, _ = cv2.connectedComponentsWithStats(grid)
    for k in range(1, n):
        x, y, w, h, a = st[k]
        sub_h = hl[y:y + h, x:x + w]; sub_v = vl[y:y + h, x:x + w]
        nh = cv2.connectedComponents((sub_h > 0).astype(np.uint8))[0] - 1; nv = cv2.connectedComponents((sub_v > 0).astype(np.uint8))[0] - 1
        if w > 0.12 * W and h > 0.02 * H and nh >= 3 and nv >= 2 and y > 0.07 * H and not (w > 0.7 * W and h > 0.4 * H):
            tables.append((int(x), int(y), int(w), int(h)))
    # non-text graphics
    ink = cv2.bitwise_and(bw, cv2.bitwise_not(tmask))
    ink = cv2.bitwise_and(ink, cv2.bitwise_not(grid))
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    blob = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (41, 41)))
    figs = []
    n, lab, st, _ = cv2.connectedComponentsWithStats(blob)
    for k in range(1, n):
        x, y, w, h, a = st[k]
        dens = (ink[y:y + h, x:x + w] > 0).mean()
        if w > 0.04 * W and h > 0.025 * H and y > 0.07 * H and y + h < 0.97 * H and dens > 0.01 \
           and not any(x >= tx - 20 and y >= ty - 20 and x + w <= tx + tw + 20 and y + h <= ty + th + 20 for tx, ty, tw, th in tables):
            figs.append((int(x), int(y), int(w), int(h)))
    # question anchors at the left margin
    anchors = []
    for t, x, y, w, h, c in words:
        m = re.match(r"^[^\d(]{0,2}(\d{1,2})[.,]*$", t)
        if m and x < 0.19 * W and 1 <= int(m.group(1)) <= 40 and y > 0.05 * H:
            anchors.append((int(m.group(1)), y))
    anchors.sort(key=lambda a: a[1]); best = []
    for s0 in range(len(anchors)):              # longest increasing run with small gaps
        run = [anchors[s0]]
        for q, y in anchors[s0 + 1:]:
            if q > run[-1][0] and q - run[-1][0] <= 3: run.append((q, y))
        if len(run) > len(best): best = run
    clean = best
    return g, figs, tables, clean, H, W

def assign(regions, anchors, H):
    out = []
    for (x, y, w, h) in regions:
        cy = y + h / 2; q = None
        for k, (qq, ay) in enumerate(anchors):
            nxt = anchors[k + 1][1] if k + 1 < len(anchors) else H
            if ay - 30 <= cy < nxt: q = qq
        if q is None and anchors and cy < anchors[0][1]: q = ("prev", anchors[0][0] - 1)
        out.append(q)
    return out

recs = []; flags = {(y, q): dict(fig=0, table=0) for y in PAGES for q in range(1, 41)}
for y, pages in PAGES.items():
    for p in pages:
        path = f"{IMG}/{y}-{p:02d}.png"
        g, figs, tables, anchors, H, W = page_analysis(path)
        vis = cv2.cvtColor(cv2.resize(g, (W // 3, H // 3)), cv2.COLOR_GRAY2BGR)
        for kind, regs in [("figure", figs), ("table", tables)]:
            for (x, yy, w, h), q in zip(regs, assign(regs, anchors, H)):
                if isinstance(q, tuple): q = q[1]
                recs.append(dict(year=y, page=p, kind=kind, x=x, y=yy, w=w, h=h, qno=q))
                if q and 1 <= q <= 40: flags[(y, q)]["fig" if kind == "figure" else "table"] += 1
                col = (0, 0, 255) if kind == "figure" else (255, 0, 0)
                cv2.rectangle(vis, (x // 3, yy // 3), ((x + w) // 3, (yy + h) // 3), col, 2)
                cv2.putText(vis, f"{kind[0]}{q}", (x // 3, yy // 3 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
                crop = g[yy:yy + h, x:x + w]; cv2.imwrite(f"{OUT}/crops/{y}_p{p}_{kind}_{x}_{yy}_q{q}.png", crop)
        for q, ay in anchors: cv2.putText(vis, str(q), (5, ay // 3 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 150, 0), 1)
        cv2.imwrite(f"{OUT}/overlay/{y}-{p:02d}.jpg", vis)
        print(y, p, "figs", len(figs), "tables", len(tables), "anchors", [a[0] for a in anchors])
json.dump(recs, open(f"{OUT}/cv_regions.json", "w"), indent=1)
pd.DataFrame([dict(year=y, qno=q, cv_figure=v["fig"] > 0, cv_table=v["table"] > 0) for (y, q), v in flags.items()]).to_csv(f"{OUT}/cv_item_flags.csv", index=False)
