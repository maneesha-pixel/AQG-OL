"""Blueprint (question-position) analysis and concept-novelty null for O/L Paper I, 2017-2022."""
import json, os, re, random
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
SEED = 42; rng = np.random.default_rng(SEED); random.seed(SEED)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("OL_OUT", os.path.join(ROOT, "results", "rerun"))
items = [i for i in json.load(open(os.environ.get("OL_ITEMS", os.path.join(ROOT, "data", "ol_papers", "ol_items.json")))) if i["found"]]
ann = pd.read_csv(f"{OUT}/ol_items_annotated.csv")
YEARS = sorted(set(ann.year)); n = len(items)
texts = [re.sub(r"\(\d\)", " ", i["text"]) for i in items]
S = cosine_similarity(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)); np.fill_diagonal(S, 0)
year = ann.year.values; qno = ann.qno.values; subj = ann.subject.values
cross = [(a, b) for a in range(n) for b in range(a + 1, n) if year[a] != year[b]]
same = np.array([qno[a] == qno[b] for a, b in cross]); sim = np.array([S[a, b] for a, b in cross])
obs = sim[same].mean() - sim[~same].mean()
# permutation: shuffle question numbers within each year
null = []
for _ in range(5000):
    q2 = qno.copy()
    for y in YEARS:
        idx = np.where(year == y)[0]; q2[idx] = rng.permutation(q2[idx])
    s2 = np.array([q2[a] == q2[b] for a, b in cross]); null.append(sim[s2].mean() - sim[~s2].mean())
res = dict(sim_same_position=float(sim[same].mean()), sim_diff_position=float(sim[~same].mean()), diff=float(obs),
           perm_p=float((1 + sum(x >= obs for x in null)) / 5001), ratio=float(sim[same].mean() / sim[~same].mean()))
# subject agreement by position
agree = np.array([subj[a] == subj[b] for a, b in cross])
o2 = agree[same].mean(); null2 = []
for _ in range(5000):
    q2 = qno.copy()
    for y in YEARS:
        idx = np.where(year == y)[0]; q2[idx] = rng.permutation(q2[idx])
    s2 = np.array([q2[a] == q2[b] for a, b in cross]); null2.append(agree[s2].mean())
res.update(subject_agree_same_position=float(o2), subject_agree_null_mean=float(np.mean(null2)),
           subject_agree_perm_p=float((1 + sum(x >= o2 for x in null2)) / 5001))
# position blocks: subject share by question-number block (1-10, 11-20, 21-30, 31-40)
ann["block"] = pd.cut(ann.qno, [0, 10, 20, 30, 40], labels=["Q1–10", "Q11–20", "Q21–30", "Q31–40"])
res["subject_by_block"] = pd.crosstab(ann.block, ann.subject, normalize="index").round(3).to_dict()
res["visual_by_block"] = ann.groupby("block", observed=True).visual_dependent.mean().round(3).to_dict()
# concept novelty null: shuffle items across years (sizes fixed) and recompute novelty curve
csets = lambda yr: {y: set(c for c, yy in zip(ann.concepts.fillna(""), yr) if yy == y for c in c.split("; ") if c) for y in YEARS}
def novelty(yr):
    cs = csets(yr); seen = set(); out = []
    for k, y in enumerate(YEARS):
        if k: out.append(len(cs[y] - seen) / len(cs[y]))
        seen |= cs[y]
    return out
obsn = novelty(year); nulln = np.array([novelty(rng.permutation(year)) for _ in range(2000)])
res["novelty_observed"] = dict(zip(map(str, YEARS[1:]), obsn)); res["novelty_null_mean"] = dict(zip(map(str, YEARS[1:]), nulln.mean(0).round(4).tolist()))
res["novelty_null_p_lower"] = dict(zip(map(str, YEARS[1:]), [float((1 + (nulln[:, k] <= obsn[k]).sum()) / 2001) for k in range(len(obsn))]))
res["novelty_null_p_higher"] = dict(zip(map(str, YEARS[1:]), [float((1 + (nulln[:, k] >= obsn[k]).sum()) / 2001) for k in range(len(obsn))]))
json.dump(res, open(f"{OUT}/ol_blueprint_results.json", "w"), indent=1)
print(json.dumps(res, indent=1))
