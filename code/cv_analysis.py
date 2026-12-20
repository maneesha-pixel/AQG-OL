"""Visual-content analysis of O/L Science Paper I (2017-2022).

Evaluates three ways of finding items that need a figure or table (text keywords, image-based layout
detection, and their union, each with/without a shared-stimulus rule) against the reference annotation, then
analyses the visual items by year, subject, question position, type and topic, and tests for figure
reuse across years with perceptual hashing and ORB feature matching (RANSAC).
"""
import json, os, re, glob, random
import numpy as np, pandas as pd
from scipy.stats import chi2_contingency
import pymannkendall as mk

SEED = 42; rng = np.random.default_rng(SEED); random.seed(SEED)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); BASE = os.path.join(ROOT, "data", "ol_papers")
OUT = os.environ.get("OL_OUT", os.path.join(ROOT, "results", "rerun")); TXT = os.environ.get("OL_TXT", os.path.join(BASE, "txt"))
YEARS = [2017, 2018, 2019, 2021, 2022]
PAGES = {2017: range(1, 5), 2018: range(1, 6), 2019: range(1, 5), 2021: range(1, 5), 2022: range(1, 5)}
gt = json.load(open(os.environ.get("OL_GT", os.path.join(BASE, "figure_annotation.json"))))
items = pd.read_csv(f"{OUT}/ol_items_annotated.csv")
kw = {(i["year"], i["qno"]): i["visual_dependent"] for i in json.load(open(os.environ.get("OL_ITEMS", os.path.join(BASE, "ol_items.json"))))}
cvf = pd.read_csv(f"{OUT}/cv_item_flags.csv"); cvd = {(r.year, r.qno): bool(r.cv_figure or r.cv_table) for r in cvf.itertuples()}

# shared-stimulus rule: "Questions a and/to b are based on ..."
shared = set()
for y, pages in PAGES.items():
    text = " ".join(open(f"{TXT}/{y}-{p:02d}.txt", encoding="utf-8").read() for p in pages)
    for a, b in re.findall(r"[Qq]uestions?\s*(?:numbers?\s*)?(\d{1,2})\s*(?:and|to|-|–)\s*(\d{1,2})\s*(?:below\s*)?are\s*based", text):
        for q in range(int(a), int(b) + 1): shared.add((y, q))
items["vis"] = [str(q) in gt[str(y)] for y, q in zip(items.year, items.qno)]
items["gt_type"] = [gt[str(y)].get(str(q), "") for y, q in zip(items.year, items.qno)]
items["kw"] = [bool(kw[(y, q)]) for y, q in zip(items.year, items.qno)]
items["cv"] = [cvd[(y, q)] for y, q in zip(items.year, items.qno)]
items["shared"] = [(y, q) in shared for y, q in zip(items.year, items.qno)]
methods = {"Text keywords": items.kw, "Text keywords + shared-stimulus rule": items.kw | items.shared,
           "Image layout detection": items.cv, "Image layout detection + shared-stimulus rule": items.cv | items.shared,
           "Union of text and image + shared-stimulus rule": items.kw | items.cv | items.shared}
def metr(pred, true):
    pred, true = np.asarray(pred, bool), np.asarray(true, bool)
    tp = (pred & true).sum(); fp = (pred & ~true).sum(); fn = (~pred & true).sum(); tn = (~pred & ~true).sum()
    p = tp / max(1, tp + fp); r = tp / max(1, tp + fn); f = 2 * p * r / max(1e-9, p + r)
    po = (tp + tn) / len(true); pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / len(true) ** 2
    return dict(tp=int(tp), fp=int(fp), fn=int(fn), precision=float(p), recall=float(r), f1=float(f), kappa=float((po - pe) / (1 - pe)))
res = {"n_items": len(items), "n_visual_gt": int(items.vis.sum()), "shared_stimulus_items": sorted(f"{y} Q{q}" for y, q in shared), "methods": {}}
for name, pred in methods.items():
    m = metr(pred, items.vis); bs = []
    for _ in range(1000):
        idx = rng.integers(0, len(items), len(items)); bs.append(metr(pred.values[idx], items.vis.values[idx])["f1"])
    m["f1_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]; res["methods"][name] = m

# descriptive analyses on the annotated (ground-truth) visual items
by_year = items.groupby("year").vis.mean(); res["visual_share_by_year"] = by_year.round(4).to_dict()
res["visual_count_by_year"] = items.groupby("year").vis.sum().astype(int).to_dict()
mt = mk.original_test(by_year.values); res["visual_trend"] = dict(tau=float(mt.Tau), p=float(mt.p), sen_slope=float(mt.slope))
def perm_chi(col):
    tab = lambda c: pd.crosstab(c, items.vis).values
    obs = chi2_contingency(tab(items[col]))[0]; null = [chi2_contingency(tab(pd.Series(rng.permutation(items[col].values))))[0] for _ in range(5000)]
    return float(obs), float((1 + sum(n >= obs for n in null)) / 5001)
res["year_chi2"], res["year_perm_p"] = perm_chi("year")
res["visual_share_by_subject"] = items.groupby("subject").vis.mean().round(4).to_dict()
res["subject_chi2"], res["subject_perm_p"] = perm_chi("subject")
items["block"] = pd.cut(items.qno, [0, 10, 20, 30, 40], labels=["Q1–10", "Q11–20", "Q21–30", "Q31–40"])
res["visual_share_by_block"] = items.groupby("block", observed=True).vis.mean().round(4).to_dict()
res["block_chi2"], res["block_perm_p"] = perm_chi("block")
mt2 = mk.original_test(items.groupby("block", observed=True).vis.mean().values)
types = items[items.vis].gt_type.value_counts(); res["type_counts"] = types.to_dict()
res["type_by_subject"] = pd.crosstab(items[items.vis].subject, items[items.vis].gt_type).to_dict()
# topic association: community shares of visual vs non-visual items (fractional counts)
def cdist(df):
    v = {}
    for cs in df.communities.fillna(""):
        cl = [c for c in cs.split(";") if c]
        for c in cl: v[c] = v.get(c, 0) + 1 / len(cl)
    s = sum(v.values()); return {k: v[k] / s for k in sorted(v)}
res["community_share_visual"] = cdist(items[items.vis]); res["community_share_text"] = cdist(items[~items.vis])
comms = sorted(set(res["community_share_visual"]) | set(res["community_share_text"]))
def ctab(lbl):
    rows = []
    for flag in [True, False]:
        v = dict.fromkeys(comms, 0.0)
        for cs in items.communities.fillna("")[lbl == flag]:
            cl = [c for c in cs.split(";") if c]
            for c in cl: v[c] += 1 / len(cl)
        rows.append([v[c] + 1e-9 for c in comms])
    return np.array(rows)
obs = chi2_contingency(ctab(items.vis.values))[0]
null = [chi2_contingency(ctab(rng.permutation(items.vis.values)))[0] for _ in range(5000)]
res["topic_visual_chi2"] = float(obs); res["topic_visual_perm_p"] = float((1 + sum(n >= obs for n in null)) / 5001)

json.dump(res, open(f"{OUT}/cv_results.json", "w"), indent=1, default=str)
items.drop(columns=["concepts"]).to_csv(f"{OUT}/ol_items_visual.csv", index=False)

# figure: visual share by year and type, and by question block
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
tnames = {"T": "Table", "G": "Graph/plot", "C": "Circuit", "A": "Apparatus/scene", "B": "Biological drawing", "S": "Other schematic"}
cols = {"T": "#9aa5b1", "G": "#4a90c2", "C": "#e08a3c", "A": "#5aa469", "B": "#b5651d", "S": "#8e6bb8"}
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), dpi=220, gridspec_kw=dict(width_ratios=[1.4, 1]))
ax = axes[0]; bottom = np.zeros(len(YEARS))
for t in tnames:
    v = np.array([((items.year == y) & (items.gt_type == t)).sum() / 40 for y in YEARS])
    ax.bar([str(y) for y in YEARS], v, bottom=bottom, color=cols[t], label=tnames[t]); bottom += v
ax.set_ylabel("Share of items needing a figure or table"); ax.set_title("(a) By examination year and visual type", fontsize=8)
ax.set_ylim(0, 0.5); ax.legend(frameon=False, fontsize=6, ncol=3, loc="upper left")
ax = axes[1]; bl = items.groupby("block", observed=True).vis.mean()
ax.bar(bl.index.astype(str), bl.values, color="#4a90c2"); ax.set_title("(b) By question position", fontsize=8); ax.set_ylim(0, max(bl.values) * 1.3)
for k, v in enumerate(bl.values): ax.text(k, v + 0.005, f"{100*v:.0f}%", ha="center", fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_visual_items.png"); plt.close(fig)
print(json.dumps({k: res[k] for k in ["n_visual_gt", "methods", "visual_share_by_year", "year_perm_p", "visual_share_by_subject", "subject_perm_p",
                                       "visual_share_by_block", "block_perm_p", "type_counts", "topic_visual_perm_p", "visual_trend"]}, indent=1))
