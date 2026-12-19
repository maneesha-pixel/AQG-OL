"""Temporal analysis of Sri Lankan G.C.E. O/L Science Paper I (2017, 2018, 2019, 2021, 2022).

Uses the Science Concept Graph (SCG) of gds_v2.py (rebuilt identically) and the parsed O/L items.
Analyses: subject classification, topic (community) composition by year, permutation tests,
Jensen-Shannon drift, Mann-Kendall/Sen trend tests, concept novelty, topic diversity,
cross-year near-duplicate graph, and comparison with MCQL O-Level items.
"""
import json, math, os, re, glob, random, sys
from collections import Counter, defaultdict
import numpy as np, pandas as pd, networkx as nx
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency
import pymannkendall as mk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report
from sklearn.metrics.pairwise import cosine_similarity

SEED = 42; rng = np.random.default_rng(SEED); random.seed(SEED)
ROOT = os.environ.get("AQG_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OLJ = os.environ.get("OL_ITEMS", os.path.join(ROOT, "data", "ol_papers", "ol_items.json"))
OUT = os.environ.get("OL_OUT", os.path.join(ROOT, "results", "rerun")); os.makedirs(OUT, exist_ok=True)
YEARS = [2017, 2018, 2019, 2021, 2022]

# ---------------------------------------------------------------- rebuild SCG exactly as gds_v2.py
src = open(os.path.join(ROOT, "code", "gds_v2.py")).read()
cut = src.index("# ------------------------------------------------------------------ graph model")
g = {"__file__": os.path.join(ROOT, "code", "gds_v2.py")}
exec(compile(src[:cut], "gds_v2_head", "exec"), g)     # data loading, lexicon, build_graph
G, D = g["build_graph"](g["S_tr"] + g["S_va"] + g["M_tr"] + g["M_va"])
comms = sorted(nx.community.louvain_communities(G, weight="weight", seed=SEED), key=len, reverse=True)
pr = nx.pagerank(G, weight="weight")
major = [c for c in comms if len(c) >= 20]; K = len(major)
cid = {x: i for i, c in enumerate(major) for x in c}
SKIP = {"even", "down", "together", "move", "moves", "red", "caused", "addition", "range", "release", "complex"}
labels = [", ".join([x for x in sorted(c, key=lambda x: pr[x], reverse=True) if x not in SKIP][:2]) for c in major]
extract, norm = g["extract"], g["norm"]
print("SCG", G.number_of_nodes(), G.number_of_edges(), "major communities", K, [len(c) for c in major])

items = [i for i in json.load(open(OLJ)) if i["found"]]
for it in items:
    it["concepts"] = sorted(c for c in extract(it["text"]) if c in G)
    it["comms"] = sorted({cid[c] for c in it["concepts"] if c in cid})
res = {"n_items": len(items), "by_year": Counter(i["year"] for i in items),
       "visual_dependent": sum(i["visual_dependent"] for i in items),
       "mapped": sum(1 for i in items if i["comms"]), "mean_concepts": float(np.mean([len(i["concepts"]) for i in items])),
       "communities": labels}

# ---------------------------------------------------------------- A. subject classifier (trained on MCQL)
mc_tr, mc_te = g["M_tr"] + g["M_va"], g["M_te"]
txt = lambda x: f"{x['stem']} {x['key']} {' '.join(x['ds'])}"
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
Xtr = vec.fit_transform([txt(x) for x in mc_tr]); ytr = [x["subject"] for x in mc_tr]
clf = LogisticRegression(max_iter=2000, C=5, class_weight="balanced").fit(Xtr, ytr)
pte = clf.predict(vec.transform([txt(x) for x in mc_te])); yte = [x["subject"] for x in mc_te]
res["subject_clf_macroF1_MCQLtest"] = f1_score(yte, pte, average="macro")
res["subject_clf_acc_MCQLtest"] = float(np.mean(np.array(pte) == np.array(yte)))
P = clf.predict_proba(vec.transform([i["text"] for i in items]))
for it, p in zip(items, P): it["subject"] = clf.classes_[p.argmax()]; it["subject_conf"] = float(p.max())
subj = sorted(clf.classes_)
sub_share = pd.DataFrame([[np.mean([i["subject"] == s for i in items if i["year"] == y]) for s in subj] for y in YEARS], index=YEARS, columns=subj)
res["subject_share"] = sub_share.round(4).to_dict()

# ---------------------------------------------------------------- B. topic composition by year
def comm_dist(its):
    v = np.zeros(K)
    for i in its:
        for c in i["comms"]: v[c] += 1 / len(i["comms"])
    return v
M = np.array([comm_dist([i for i in items if i["year"] == y]) for y in YEARS])
share = M / M.sum(1, keepdims=True)
res["community_share"] = {str(y): share[k].round(4).tolist() for k, y in enumerate(YEARS)}
# permutation test: does the year explain topic composition? (chi-square statistic on fractional counts)
mapped = [i for i in items if i["comms"]]; yrs = np.array([i["year"] for i in mapped])
def stat(yv):
    T = np.array([comm_dist([mapped[j] for j in np.where(yv == y)[0]]) for y in YEARS]) + 1e-9
    return chi2_contingency(T)[0]
obs = stat(yrs); perm = [stat(rng.permutation(yrs)) for _ in range(5000)]
res["topic_year_chi2"] = float(obs); res["topic_year_perm_p"] = float((1 + sum(p >= obs for p in perm)) / (1 + len(perm)))
# subject × year permutation test
sy = np.array([i["subject"] for i in items]); yy = np.array([i["year"] for i in items])
def stat2(yv): return chi2_contingency(pd.crosstab(yv, sy).values)[0]
o2 = stat2(yy); p2 = [stat2(rng.permutation(yy)) for _ in range(5000)]
res["subject_year_chi2"] = float(o2); res["subject_year_perm_p"] = float((1 + sum(p >= o2 for p in p2)) / 5001)

# ---------------------------------------------------------------- C. drift: Jensen-Shannon divergence
def jsd(a, b): return float(jensenshannon(a, b, base=2) ** 2)
pooled = M.sum(0) / M.sum()
cons = []
for k in range(1, len(YEARS)):
    y0, y1 = YEARS[k - 1], YEARS[k]
    a = [i for i in mapped if i["year"] == y0]; b = [i for i in mapped if i["year"] == y1]
    val = jsd(share[k - 1], share[k])
    # null: JSD between two random halves of the pooled two-year sample of the same sizes
    both = a + b; null = []
    for _ in range(2000):
        random.shuffle(both); A, B = both[:len(a)], both[len(a):]
        da, db = comm_dist(A), comm_dist(B); null.append(jsd(da / da.sum(), db / db.sum()))
    cons.append(dict(pair=f"{y0}–{y1}", jsd=val, null_mean=float(np.mean(null)), p=float((1 + sum(n >= val for n in null)) / 2001)))
res["consecutive_jsd"] = cons
res["jsd_to_pooled"] = {str(y): jsd(share[k], pooled) for k, y in enumerate(YEARS)}

# ---------------------------------------------------------------- D. trend tests (Mann-Kendall + Sen's slope)
def mktest(series):
    r = mk.original_test(series)
    return dict(tau=float(r.Tau), p=float(r.p), sen_slope_per_exam=float(r.slope), trend=r.trend)
trends = {}
for s in subj: trends[f"subject:{s}"] = mktest(sub_share[s].values)
for c in range(K): trends[f"community:C{c+1} ({labels[c]})"] = mktest(share[:, c])
ent = [float(-(share[k][share[k] > 0] * np.log2(share[k][share[k] > 0])).sum()) for k in range(len(YEARS))]
trends["topic_entropy"] = mktest(ent); res["topic_entropy"] = dict(zip(map(str, YEARS), ent))
lens = [float(np.mean([len(i["text"].split()) for i in items if i["year"] == y])) for y in YEARS]
trends["mean_item_length_words"] = mktest(lens); res["mean_item_length"] = dict(zip(map(str, YEARS), lens))
vis = [float(np.mean([i["visual_dependent"] for i in items if i["year"] == y])) for y in YEARS]
trends["share_visual_items"] = mktest(vis); res["share_visual"] = dict(zip(map(str, YEARS), vis))
# Benjamini-Hochberg over all trend tests
ks = list(trends); ps = np.array([trends[k]["p"] for k in ks]); o = np.argsort(ps); m = len(ps); q = np.empty(m); run = 1.0
for r_, idx in enumerate(o[::-1]):
    rank = m - r_; run = min(run, ps[idx] * m / rank); q[idx] = run
for k, qq in zip(ks, q): trends[k]["q_BH"] = float(qq)
res["trends"] = trends

# ---------------------------------------------------------------- E. concept novelty and overlap
seen = set(); nov = {}; jac = {}
csets = {y: set(c for i in items if i["year"] == y for c in i["concepts"]) for y in YEARS}
for k, y in enumerate(YEARS):
    nov[str(y)] = (len(csets[y] - seen) / len(csets[y])) if k else None; seen |= csets[y]
    if k: jac[f"{YEARS[k-1]}–{y}"] = len(csets[y] & csets[YEARS[k - 1]]) / len(csets[y] | csets[YEARS[k - 1]])
res["concepts_per_year"] = {str(y): len(csets[y]) for y in YEARS}; res["novelty"] = nov; res["jaccard_consecutive"] = jac
core = set.intersection(*csets.values()); res["core_concepts_all_years"] = sorted(core, key=lambda x: -pr[x])[:20]; res["n_core"] = len(core)
# year-wise graph spread: mean shortest-path length among the year's concepts in the SCG (sampled pairs)
lcc = G.subgraph(max(nx.connected_components(G), key=len))
spread = {}
for y in YEARS:
    cs = sorted(c for c in csets[y] if c in lcc); pairs = [random.sample(cs, 2) for _ in range(300)]
    spread[str(y)] = float(np.mean([nx.shortest_path_length(lcc, a, b) for a, b in pairs]))
res["concept_spread_mean_path"] = spread

# ---------------------------------------------------------------- F. cross-year near-duplicate graph
texts = [re.sub(r"\(\d\)", " ", i["text"]) for i in items]
X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
S = cosine_similarity(X); np.fill_diagonal(S, 0)
dup = {}
for th in [0.4, 0.5, 0.6]:
    iu = np.argwhere(np.triu(S) >= th)
    cross = [(a, b) for a, b in iu if items[a]["year"] != items[b]["year"]]
    dup[str(th)] = dict(pairs=int(len(iu)), cross_year_pairs=len(cross),
                        items_with_cross_year_match=len({x for p in cross for x in p}))
res["near_duplicates"] = dup
iu = np.argwhere(np.triu(S) >= 0.4); top = sorted([(S[a, b], a, b) for a, b in iu if items[a]["year"] != items[b]["year"]], reverse=True)[:6]
res["top_cross_year_pairs"] = [dict(sim=float(s), a=f"{items[a]['year']} Q{items[a]['qno']}", b=f"{items[b]['year']} Q{items[b]['qno']}",
                                    a_text=items[a]["text"][:160], b_text=items[b]["text"][:160]) for s, a, b in top]
# null for cross-year similarity: max similarity of each item to other years vs within-year
best_cross = [max(S[i, j] for j in range(len(items)) if items[j]["year"] != items[i]["year"]) for i in range(len(items))]
res["mean_best_cross_year_similarity"] = float(np.mean(best_cross))

# ---------------------------------------------------------------- G. comparison with MCQL O-Level items
ol_mcql = [x for x in g["mc"] if x["level"] == "O-Level"]
v = np.zeros(K)
for x in ol_mcql:
    cs = {cid[c] for c in extract(x["stem"] + " " + x["key"]) if c in cid}
    for c in cs: v[c] += 1 / len(cs)
mcql_share = v / v.sum(); res["mcql_olevel_share"] = mcql_share.round(4).tolist()
res["jsd_SL_OL_vs_MCQL_OLevel"] = jsd(pooled, mcql_share)
# bootstrap null: JSD between two random O/L half-samples, to scale the comparison
bs = []
for _ in range(1000):
    smp = [mapped[j] for j in rng.integers(0, len(mapped), len(mapped))]; d = comm_dist(smp); bs.append(jsd(d / d.sum(), pooled))
res["jsd_OL_bootstrap_95"] = float(np.percentile(bs, 95))
sl_subj = Counter(i["subject"] for i in items); mc_subj = Counter(x["subject"] for x in ol_mcql)
res["subject_share_SL_pooled"] = {s: sl_subj[s] / len(items) for s in subj}
res["subject_share_MCQL_OLevel"] = {s: mc_subj[s] / len(ol_mcql) for s in subj}

json.dump(res, open(f"{OUT}/ol_temporal_results.json", "w"), indent=1, default=lambda o: dict(o) if isinstance(o, Counter) else str(o))
pd.DataFrame([dict(year=i["year"], qno=i["qno"], subject=i["subject"], subject_conf=round(i["subject_conf"], 3),
                   visual_dependent=i["visual_dependent"], n_concepts=len(i["concepts"]), communities=";".join(f"C{c+1}" for c in i["comms"]),
                   concepts="; ".join(i["concepts"])) for i in items]).to_csv(f"{OUT}/ol_items_annotated.csv", index=False)

# ---------------------------------------------------------------- figures
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), dpi=220, gridspec_kw=dict(width_ratios=[1, 1.6]))
ax = axes[0]; bottom = np.zeros(len(YEARS)); cols = {"biology": "#5aa469", "chemistry": "#e08a3c", "physics": "#4a90c2"}
for s in subj:
    ax.bar([str(y) for y in YEARS], sub_share[s].values, bottom=bottom, color=cols.get(s, "#999"), label=s.capitalize()); bottom += sub_share[s].values
ax.set_ylabel("Share of items"); ax.set_title("(a) Subject composition", fontsize=8); ax.legend(frameon=False, fontsize=6.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.32))
ax = axes[1]; im = ax.imshow(share.T, aspect="auto", cmap="Blues")
ax.set_xticks(range(len(YEARS))); ax.set_xticklabels(YEARS); ax.set_yticks(range(K)); ax.set_yticklabels([f"C{c+1} {labels[c]}" for c in range(K)], fontsize=6.5)
for a in range(len(YEARS)):
    for b in range(K): ax.text(a, b, f"{100*share[a,b]:.0f}", ha="center", va="center", fontsize=6, color="white" if share[a, b] > .25 else "black")
ax.set_title("(b) Topic (community) composition, %", fontsize=8); fig.colorbar(im, ax=ax, fraction=0.03)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_ol_temporal.png"); plt.close(fig)
# cross-year similarity network (visual): each item linked to its two most similar items
Hn = nx.Graph(); pal = {2017: "#1b9e77", 2018: "#d95f02", 2019: "#7570b3", 2021: "#e7298a", 2022: "#66a61e"}
for k, i in enumerate(items): Hn.add_node(k, year=i["year"])
for a in range(len(items)):
    for b in np.argsort(-S[a])[:2]: Hn.add_edge(int(a), int(b), w=float(S[a, b]))
pos = nx.spring_layout(Hn, seed=SEED, k=0.09, iterations=400, weight="w")
fig, ax = plt.subplots(figsize=(6.4, 5.0), dpi=220)
cross_e = [(a, b) for a, b in Hn.edges if items[a]["year"] != items[b]["year"]]; same_e = [e for e in Hn.edges if e not in cross_e]
strong = [(a, b) for a, b in cross_e if Hn[a][b]["w"] >= 0.3]
nx.draw_networkx_edges(Hn, pos, edgelist=[e for e in Hn.edges if e not in strong], edge_color="#c8c8c8", width=0.5, ax=ax)
nx.draw_networkx_edges(Hn, pos, edgelist=strong, edge_color="#c0392b", width=[0.8 + 3 * Hn[a][b]["w"] for a, b in strong], ax=ax)
nx.draw_networkx_nodes(Hn, pos, node_color=[pal[items[k]["year"]] for k in Hn], node_size=16, ax=ax, linewidths=0)
for a, b in strong:
    if items[a]["qno"] == items[b]["qno"]:
        x, y = (pos[a] + pos[b]) / 2; ax.text(x, y, f"Q{items[a]['qno']}", fontsize=6, color="#c0392b")
for y, c in pal.items(): ax.scatter([], [], c=c, s=16, label=str(y))
ax.legend(frameon=False, fontsize=7, loc="upper left", title="Exam year", title_fontsize=7); ax.axis("off"); fig.tight_layout()
fig.savefig(f"{OUT}/fig_ol_similarity_network.png"); plt.close(fig)
print(json.dumps({k: res[k] for k in ["n_items", "mapped", "subject_clf_macroF1_MCQLtest", "topic_year_perm_p", "subject_year_perm_p", "consecutive_jsd", "jsd_SL_OL_vs_MCQL_OLevel", "jsd_OL_bootstrap_95", "near_duplicates", "novelty", "n_core"]}, indent=1, default=str))
