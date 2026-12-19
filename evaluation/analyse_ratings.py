"""Summarise completed rating sheets and compute inter-rater agreement.

Usage: python analyse_ratings.py items_for_rating.csv rating_sheet_rater1.csv rating_sheet_rater2.csv [...]
Reports per model: mean (SD) per criterion, % rated >= 4, % usable after minor edits,
and Krippendorff's alpha (ordinal) per criterion across raters.
"""
import sys, numpy as np, pandas as pd, krippendorff
items = pd.read_csv(sys.argv[1])[["item_id", "model"]]
sheets = [pd.read_csv(p) for p in sys.argv[2:]]
crit = ["grammar_1to5", "accuracy_1to5", "relevance_1to5", "curriculum_alignment_1to5", "distractor_quality_1to5"]
long = pd.concat([s.assign(rater=i + 1) for i, s in enumerate(sheets)]).merge(items, on="item_id")
rows = []
for m, g in long.groupby("model"):
    for c in crit:
        v = pd.to_numeric(g[c], errors="coerce").dropna()
        rows.append(dict(model=m, criterion=c.replace("_1to5", ""), mean=v.mean(), sd=v.std(), pct_ge4=100 * (v >= 4).mean(), n=len(v)))
    u = g["usable_after_edit_yes_no"].astype(str).str.lower().str.startswith("y")
    rows.append(dict(model=m, criterion="usable_after_edit_%", mean=100 * u.mean(), sd=np.nan, pct_ge4=np.nan, n=len(u)))
print(pd.DataFrame(rows).round(2).to_string(index=False))
print("\nKrippendorff's alpha (ordinal):")
for c in crit:
    M = np.array([pd.to_numeric(s.set_index("item_id").loc[items.item_id, c], errors="coerce").values for s in sheets], float)
    print(f"  {c.replace('_1to5',''):22s} {krippendorff.alpha(reliability_data=M, level_of_measurement='ordinal'):.3f}")
