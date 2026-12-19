"""Graph data science experiments (v2) for the AQG manuscript.

Data (all openly available):
  * SciQ (Welbl et al., 2017): 11,679 / 1,000 / 1,000 science MCQs with support passages
  * MCQL (Liang et al., 2018): 7.5K biology/chemistry/physics MCQs incl. O-Level items
  * WordNet 3.0 (lexical knowledge-base baseline)
Outputs results.json + figures in OUT.
"""
import json, math, os, re, glob, time, random
from collections import Counter, defaultdict
import numpy as np, pandas as pd, networkx as nx, scipy.sparse as sp
from scipy.stats import wilcoxon
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import lightgbm as lgb
from nltk.corpus import wordnet as wn

SEED = 42; rng = np.random.default_rng(SEED); random.seed(SEED)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCIQ = os.path.join(ROOT, "data", "sciq")
MCQL = os.path.join(ROOT, "data", "mcql", "raw")
OUT = os.path.join(ROOT, "results", "rerun")
MINC = 2  # minimum co-occurrence count for an edge (PMI is unreliable for singletons)
os.makedirs(OUT, exist_ok=True)
TOK = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
STOP = set("""a an the of and or in on to for by with from at as is are was were be been being this that these those
it its into than then which what who whom whose how why when where all any some no not only other such same each both more
most very can could may might will would should do does did has have had none above below true false""".split())
GENERIC = set("""one two three four five six seven eight nine ten eleven twelve twenty hundred thousand million first second third
fourth half double zero example examples used use uses using form forms different important type types kind kinds common large larger small
smaller high higher low lower time times well result results cause causes increase increases decrease decreases same the same produce
produces produced process processes thing things way ways part parts number numbers amount many much more less most least few several
other others another new old good bad best better great long short big little called known found make made makes making take takes
given give gives get gets often usually always never sometimes also only just very each every both either neither all none nothing
something anything everything a and b b and c a and c a b and c all of these all of the above none of these none of the above a only
b only c only d only i ii iii iv i and ii ii and iii i and iii true false yes no change changes changed state states level levels
area areas place places point side top bottom end begin start group groups order set sets case cases means mean reason reasons
effect effects factor factors feature features property properties quality value values unit units term terms rate rates""".split()) | {
"the same","a and b","b and c","a and c","c and d","all of these","none of these","all of the above","none of the above","i and ii","ii and iii","i and iii",
"a b and c","both a and b","neither a nor b"}
def norm(s): return " ".join(TOK.findall(str(s).lower()))
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

# ------------------------------------------------------------------ data
def sciq(split):
    d = json.load(open(f"{SCIQ}/{split}.json"))
    return [dict(stem=x["question"], key=x["correct_answer"], ds=[x["distractor1"], x["distractor2"], x["distractor3"]],
                 ctx=x.get("support") or "", src="SciQ") for x in d]
S_tr, S_va, S_te = sciq("train"), sciq("valid"), sciq("test")

mc, seen = [], set()
for f in sorted(glob.glob(f"{MCQL}/*.json")):
    base = os.path.basename(f)[5:-5]  # biology-olvl etc.
    subj = base.split("-")[0].replace("chem", "chemistry"); lvl = "O-Level" if "olvl" in base else "General"
    for x in json.load(open(f)):
        k = norm(x["sentence"]) + "||" + norm(x["answer"])
        if k in seen or not x.get("distractors"): continue
        seen.add(k)
        mc.append(dict(stem=x["sentence"], key=x["answer"], ds=list(x["distractors"])[:3], ctx="", src="MCQL", subject=subj, level=lvl))
idx = np.arange(len(mc)); rng.shuffle(idx)
strata = defaultdict(list)
for i in idx: strata[(mc[i]["subject"], mc[i]["level"])].append(i)
M_tr, M_va, M_te = [], [], []
for _, ids in strata.items():
    n = len(ids); a, b = int(.8 * n), int(.9 * n)
    M_tr += [mc[i] for i in ids[:a]]; M_va += [mc[i] for i in ids[a:b]]; M_te += [mc[i] for i in ids[b:]]
log("SciQ", len(S_tr), len(S_va), len(S_te), "MCQL", len(mc), len(M_tr), len(M_va), len(M_te))

# ------------------------------------------------------------------ lexicon & role statistics (train+valid only)
TRV = S_tr + S_va + M_tr + M_va
opt_cnt, dis_cnt = Counter(), Counter()
def ok(v): return v and v not in STOP and v not in GENERIC and len(v) > 1 and len(v.split()) <= 4 and not v.isdigit()
for it in TRV:
    k = norm(it["key"])
    if ok(k): opt_cnt[k] += 1
    for d in it["ds"]:
        d = norm(d)
        if ok(d): opt_cnt[d] += 1; dis_cnt[d] += 1
LEX = set(opt_cnt)

def extract(text, maxn=4):
    toks = TOK.findall(str(text).lower()); found = set()
    for n in range(1, maxn + 1):
        for i in range(len(toks) - n + 1):
            g = " ".join(toks[i:i + n])
            if g in LEX: found.add(g)
    return found

def build_graph(items):
    nc, pc, D = Counter(), Counter(), 0
    for it in items:   # distractors are never used as context (no label leakage)
        cs = extract(it["ctx"] + " " + it["stem"]); a = norm(it["key"])
        if a in LEX: cs.add(a)
        if len(cs) < 2: continue
        D += 1; cs = sorted(cs); nc.update(cs)
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)): pc[(cs[i], cs[j])] += 1
    G = nx.Graph()
    for (u, v), c in pc.items():
        if c < MINC: continue
        w = math.log(c * D / (nc[u] * nc[v]))
        if w > 0 and c >= MINC: G.add_edge(u, v, weight=w, count=c)
    return G, D

# ------------------------------------------------------------------ graph model
class GraphModel:
    def __init__(self, G):
        self.G = G; self.nodes = list(G.nodes); self.ix = {n: i for i, n in enumerate(self.nodes)}; n = len(self.nodes)
        A = nx.to_scipy_sparse_array(G, nodelist=self.nodes, weight="weight", format="csr").astype(np.float32)
        self.A = A; deg = np.asarray(A.sum(1)).ravel(); deg[deg == 0] = 1
        self.P = (sp.diags(1 / deg) @ A).T.tocsr().astype(np.float32)
        k = min(128, n - 2)
        E = TruncatedSVD(n_components=k, random_state=SEED).fit_transform(A)
        self.E = (E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
        comms = nx.community.louvain_communities(G, weight="weight", seed=SEED)
        self.comms = sorted(comms, key=len, reverse=True)
        self.comm = np.zeros(n, int)
        for ci, c in enumerate(self.comms):
            for x in c: self.comm[self.ix[x]] = ci
        pr = nx.pagerank(G, weight="weight"); self.pr = np.array([pr[x] for x in self.nodes], np.float32)
        self.prd = pr
        self.deg = np.array([G.degree(x) for x in self.nodes], np.float32)
        self.logf = np.array([math.log1p(opt_cnt.get(x, 0)) for x in self.nodes], np.float32)
        self.drole = np.array([(dis_cnt.get(x, 0) + 1) / (opt_cnt.get(x, 0) + 2) for x in self.nodes], np.float32)
        self.ntok = np.array([len(x.split()) for x in self.nodes])
    def ppr(self, seeds_list, alpha=0.15, iters=25):
        n = len(self.nodes); B = len(seeds_list); E = np.zeros((n, B), np.float32)
        for b, s in enumerate(seeds_list):
            if s:
                for i in s: E[i, b] = 1 / len(s)
        X = E.copy()
        for _ in range(iters): X = (1 - alpha) * (self.P @ X) + alpha * E
        return X

# ------------------------------------------------------------------ lexical / WordNet helpers
def trigrams(s): s = f"  {s} "; return {s[i:i + 3] for i in range(len(s) - 2)}
_syn = {}
def syn(x):
    if x not in _syn:
        ss = wn.synsets(x.replace(" ", "_"), pos=wn.NOUN) or (wn.synsets(x.split()[-1], pos=wn.NOUN) if x else [])
        _syn[x] = ss[0] if ss else None
    return _syn[x]
_sib = {}
_wup = {}
def wupc(a, b):
    if a is None or b is None: return 0.0
    k = (a.name(), b.name())
    if k not in _wup: _wup[k] = a.wup_similarity(b) or 0.0
    return _wup[k]
def wn_siblings(a):
    if a in _sib: return _sib[a]
    out = Counter()
    ss = wn.synsets(a.replace(" ", "_"), pos=wn.NOUN)[:3] or wn.synsets(a.split()[-1], pos=wn.NOUN)[:2]
    for s in ss:
        for h in s.hypernyms():
            for c in h.hyponyms():
                for l in c.lemma_names():
                    l = norm(l.replace("_", " "))
                    if l != a: out[l] += 1
    _sib[a] = out; return out

# ------------------------------------------------------------------ features
FEATS = ["emb_cos", "ppr_key", "ppr_stem", "cooc", "same_comm", "cand_pagerank", "cand_degree",   # graph
         "log_freq", "distractor_role", "len_match", "len_diff", "tok_jaccard", "char_tri", "wn_sibling", "wn_wup"]  # non-graph
GRAPH_FEATS = FEATS[:7]
POOL = 300

def item_scores(gm, items):
    """Full-vocabulary scores for single-signal rankers + candidate pools with features."""
    n = len(gm.nodes); keep = []
    for it in items:
        a = norm(it["key"]); gold = {norm(d) for d in it["ds"]} - {a}
        gold = [gm.ix[g] for g in gold if g in gm.ix]
        if a in gm.ix and gold: keep.append((it, gm.ix[a], gold))
    res = []
    for b0 in range(0, len(keep), 256):
        batch = keep[b0:b0 + 256]
        Xk = gm.ppr([[ai] for _, ai, _ in batch])
        stem_seeds = []
        for it, ai, _ in batch:
            s = [gm.ix[c] for c in extract(it["stem"] + " " + it["ctx"]) if c in gm.ix and gm.ix[c] != ai]
            stem_seeds.append(s or [ai])
        Xs = gm.ppr(stem_seeds)
        for j, (it, ai, gold) in enumerate(batch):
            a = gm.nodes[ai]
            cos = gm.E @ gm.E[ai]; pk = np.log(Xk[:, j] + 1e-12); ps = np.log(Xs[:, j] + 1e-12)
            row = gm.A[[ai], :].toarray().ravel()
            same = (gm.comm == gm.comm[ai]).astype(np.float32)
            sib = wn_siblings(a); wsib = np.zeros(n, np.float32)
            for l, c in sib.items():
                if l in gm.ix: wsib[gm.ix[l]] = 1.0
            z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
            single = {
                "Frequency": gm.logf.copy(),
                "WordNet co-hyponyms": wsib * 10 + gm.logf / 100,
                "Co-occurrence (PPMI)": row,
                "Personalized PageRank": pk,
                "Context PPR (stem)": ps,
                "Graph embedding (SVD)": cos,
                "Hybrid graph ranker": z(cos) + 0.5 * z(pk) + 0.3 * z(gm.logf) + 0.5 * same + 0.5 * (gm.ntok == gm.ntok[ai]),
            }
            # candidate pool: union of top lists (two-stage retrieve & rerank)
            cand = set()
            for key_, k_ in [("Graph embedding (SVD)", 120), ("Personalized PageRank", 80), ("Context PPR (stem)", 60), ("Frequency", 30)]:
                s = single[key_].copy(); s[ai] = -np.inf; cand.update(np.argpartition(-s, k_)[:k_].tolist())
            cand.update(i for i in np.nonzero(wsib)[0][:40].tolist())
            atri = trigrams(a); atok = set(a.split())
            sa = syn(a)
            cand.discard(ai); cand = np.array(sorted(cand))
            F = np.zeros((len(cand), len(FEATS)), np.float32)
            for r, ci in enumerate(cand):
                c = gm.nodes[ci]; ct = set(c.split())
                sc = syn(c); wup = wupc(sa, sc)
                F[r] = [cos[ci], pk[ci], ps[ci], row[ci], same[ci], math.log(gm.pr[ci] + 1e-12), math.log1p(gm.deg[ci]),
                        gm.logf[ci], gm.drole[ci], float(gm.ntok[ci] == gm.ntok[ai]), abs(gm.ntok[ci] - gm.ntok[ai]),
                        len(ct & atok) / len(ct | atok), len(trigrams(c) & atri) / len(trigrams(c) | atri), wsib[ci], wup or 0]
            res.append(dict(item=it, ai=ai, gold=gold, single=single, cand=cand, F=F))
    return res

def ranks_from_scores(s, ai, gold):
    s = s.astype(np.float64).copy(); s[ai] = -np.inf
    order = np.argsort(-s, kind="stable"); rk = np.empty(len(s), int); rk[order] = np.arange(1, len(s) + 1)
    return sorted(rk[g] for g in gold)

def ranks_from_pool(r, pool_scores, fallback):
    """Rank pool by model score, then the rest by fallback score."""
    n = len(fallback); s = fallback.astype(np.float64).copy(); s[r["ai"]] = -np.inf
    s = (s - np.nanmin(s[np.isfinite(s)])) / (np.ptp(s[np.isfinite(s)]) + 1e-9) - 10   # rest below pool
    s[r["ai"]] = -np.inf
    s[r["cand"]] = pool_scores
    return ranks_from_scores(s, r["ai"], r["gold"])

def metrics(rlist, ng):
    return dict(r10=sum(x <= 10 for x in rlist) / ng, r50=sum(x <= 50 for x in rlist) / ng,
                hit10=float(rlist[0] <= 10), mrr=1 / rlist[0],
                ndcg10=sum(1 / math.log2(x + 1) for x in rlist if x <= 10) / sum(1 / math.log2(i + 2) for i in range(min(ng, 10))))

def summarise(per):  # per: {method: [metric dicts]}
    out = {}
    for m, L in per.items():
        d = {}
        for k in ["r10", "r50", "hit10", "mrr", "ndcg10"]:
            v = np.array([x[k] for x in L]); bs = [rng.choice(v, len(v)).mean() for _ in range(1000)]
            d[k] = [float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        out[m] = d
    return out

def holm(ps):
    items = sorted(ps.items(), key=lambda kv: kv[1]); m = len(items); adj = {}; run = 0
    for i, (k, p) in enumerate(items): run = max(run, min(1, (m - i) * p)); adj[k] = run
    return adj

# ------------------------------------------------------------------ main experiment
log("building graph")
CTX = S_tr + S_va + M_tr + M_va
G, D = build_graph(CTX)
log("graph", G.number_of_nodes(), G.number_of_edges())
gm = GraphModel(G); log("graph model ready, communities", len(gm.comms))

# LTR training data
tr_items = random.sample(S_tr, 2000) + random.sample(M_tr, 1500)
va_items = S_va + M_va
log("features train"); R_tr = item_scores(gm, tr_items)
log("features valid"); R_va = item_scores(gm, va_items)
log("features test"); R_teS = item_scores(gm, S_te); R_teM = item_scores(gm, M_te)

def to_lgb(R, cols):
    X, y, g = [], [], []
    for r in R:
        gs = set(r["gold"]); lab = np.array([1 if c in gs else 0 for c in r["cand"]])
        X.append(r["F"][:, cols]); y.append(lab); g.append(len(lab))
    return np.vstack(X), np.concatenate(y), g

def train_ltr(cols):
    Xt, yt, gt = to_lgb(R_tr, cols); Xv, yv, gv = to_lgb(R_va, cols)
    best = None
    for lr in [0.03, 0.08]:
        for leaves in [15, 31]:
            mdl = lgb.LGBMRanker(objective="lambdarank", n_estimators=600, learning_rate=lr, num_leaves=leaves,
                                 min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.9,
                                 random_state=SEED, verbose=-1)
            mdl.fit(Xt, yt, group=gt, eval_set=[(Xv, yv)], eval_group=[gv], eval_at=[10],
                    callbacks=[lgb.early_stopping(40, verbose=False)])
            sc = mdl.best_score_["valid_0"]["ndcg@10"]
            if best is None or sc > best[0]: best = (sc, mdl, dict(lr=lr, leaves=leaves, iters=mdl.best_iteration_))
    return best

ALL = list(range(len(FEATS)))
NONGRAPH = [i for i, f in enumerate(FEATS) if f not in GRAPH_FEATS]
log("training LTR full"); best_full = train_ltr(ALL)
log("training LTR non-graph"); best_ng = train_ltr(NONGRAPH)
ablate = {}
groups = {"– embedding": ["emb_cos"], "– PPR (key & stem)": ["ppr_key", "ppr_stem"], "– co-occurrence": ["cooc"],
          "– community": ["same_comm"], "– centrality": ["cand_pagerank", "cand_degree"],
          "– WordNet": ["wn_sibling", "wn_wup"], "– lexical form": ["len_match", "len_diff", "tok_jaccard", "char_tri"],
          "– option statistics": ["log_freq", "distractor_role"]}
for gname, fs in groups.items():
    cols = [i for i, f in enumerate(FEATS) if f not in fs]; log("ablation", gname); ablate[gname] = (cols, train_ltr(cols))

def evaluate(R):
    per = defaultdict(list); rr = defaultdict(list)
    for r in R:
        ng = len(r["gold"])
        for m, s in r["single"].items():
            rl = ranks_from_scores(s, r["ai"], r["gold"]); per[m].append(metrics(rl, ng)); rr[m].append(1 / rl[0])
        fb = r["single"]["Graph embedding (SVD)"]
        for name, (cols, mdl) in [("LTR – non-graph features", (NONGRAPH, best_ng[1])), ("LTR – full (graph + non-graph)", (ALL, best_full[1]))]:
            rl = ranks_from_pool(r, mdl.predict(r["F"][:, cols]), fb); per[name].append(metrics(rl, ng)); rr[name].append(1 / rl[0])
        for gname, (cols, best) in ablate.items():
            rl = ranks_from_pool(r, best[1].predict(r["F"][:, cols]), fb); per["ABL " + gname].append(metrics(rl, ng)); rr["ABL " + gname].append(1 / rl[0])
        # oracle pool recall (upper bound of reranking)
        per["_pool_recall"].append(dict(r10=len(set(r["cand"]) & set(r["gold"])) / ng, r50=0, hit10=0, mrr=0, ndcg10=0))
    S = summarise(per)
    full = np.array(rr["LTR – full (graph + non-graph)"]); ps = {}; eff = {}
    for m in rr:
        if m == "LTR – full (graph + non-graph)": continue
        o = np.array(rr[m]); dif = full - o
        try: ps[m] = float(wilcoxon(full, o, zero_method="wilcox").pvalue)
        except ValueError: ps[m] = 1.0
        pos, neg = (dif > 0).sum(), (dif < 0).sum(); eff[m] = float((pos - neg) / max(1, pos + neg))  # matched-pairs rank-biserial approx (sign-based)
    return S, holm(ps), eff, len(R)

out = {"data": dict(sciq=[len(S_tr), len(S_va), len(S_te)], mcql_total=len(mc), mcql=[len(M_tr), len(M_va), len(M_te)],
                    mcql_by=Counter(f"{x['subject']}|{x['level']}" for x in mc)),
       "graph": {}, "ltr": dict(full=best_full[2], full_val_ndcg=best_full[0], nongraph=best_ng[2], nongraph_val_ndcg=best_ng[0])}
for name, R in [("SciQ test", R_teS), ("MCQL test", R_teM),
                ("MCQL O-Level test", [r for r in R_teM if r["item"]["level"] == "O-Level"])]:
    log("evaluating", name); S, P, Ef, n = evaluate(R)
    tot = len(S_te) if name == "SciQ test" else (len(M_te) if name == "MCQL test" else sum(1 for x in M_te if x["level"] == "O-Level"))
    out[name] = dict(n_eval=n, n_total=tot, metrics=S, holm_p_vs_full=P, sign_effect_vs_full=Ef)

json.dump(out, open(f"{OUT}/results_v2_partial.json", "w"), indent=1, default=lambda o: dict(o) if isinstance(o, Counter) else str(o))
# feature importance (gain)
imp = best_full[1].booster_.feature_importance("gain"); out["ltr"]["importance"] = dict(zip(FEATS, (imp / imp.sum()).round(4).tolist()))

# ------------------------------------------------------------------ graph statistics
lcc = nx.Graph(G.subgraph(max(nx.connected_components(G), key=len)))
log("betweenness"); bc = nx.betweenness_centrality(lcc, k=100, seed=SEED, weight=None)
samp = random.Random(SEED).sample(list(G.nodes), min(2000, G.number_of_nodes()))
degs = np.array([d for _, d in G.degree()])
vals, cnts = np.unique(degs, return_counts=True); msk = vals >= 3
out["graph"] = dict(contexts=D, lexicon=len(LEX), nodes=G.number_of_nodes(), edges=G.number_of_edges(), density=nx.density(G),
    components=nx.number_connected_components(G), lcc=lcc.number_of_nodes(), mean_degree=float(degs.mean()),
    median_degree=float(np.median(degs)), max_degree=int(degs.max()), clustering=nx.average_clustering(G, nodes=samp),
    communities=len(gm.comms), modularity=nx.community.modularity(G, gm.comms, weight="weight"),
    loglog_slope=float(np.polyfit(np.log(vals[msk]), np.log(cnts[msk]), 1)[0]),
    top_pagerank=sorted(gm.prd, key=gm.prd.get, reverse=True)[:12],
    top_betweenness=sorted(bc, key=bc.get, reverse=True)[:12],
    comm_sizes=[len(c) for c in gm.comms[:10]],
    comm_top=[sorted(c, key=lambda x: gm.prd[x], reverse=True)[:7] for c in gm.comms[:10]])
# random-graph reference for clustering / modularity
Gr = nx.gnm_random_graph(G.number_of_nodes(), G.number_of_edges(), seed=SEED)
out["graph"]["random_clustering"] = nx.average_clustering(Gr, nodes=random.Random(SEED).sample(list(Gr.nodes), 2000))
out["graph"]["random_modularity"] = nx.community.modularity(Gr, nx.community.louvain_communities(Gr, seed=SEED))

# ------------------------------------------------------------------ graph-size sensitivity (unsupervised rankers)
log("size sensitivity")
sens = {}
for frac in [0.25, 0.5, 1.0]:
    sub = random.Random(SEED).sample(CTX, int(frac * len(CTX)))
    Gs, _ = build_graph(sub); gms = GraphModel(Gs); Rs = item_scores(gms, S_te)
    v = {"nodes": Gs.number_of_nodes(), "edges": Gs.number_of_edges(), "covered_items": len(Rs)}
    for m in ["Personalized PageRank", "Graph embedding (SVD)", "Hybrid graph ranker"]:
        v[m] = float(np.mean([1 / ranks_from_scores(r["single"][m], r["ai"], r["gold"])[0] for r in Rs]))
    sens[str(frac)] = v; log(frac, v)
out["size_sensitivity"] = sens

# ------------------------------------------------------------------ O-Level curriculum analysis
log("O-level analysis")
OL = [x for x in mc if x["level"] == "O-Level"]
ix_comm = {x: ci for ci, c in enumerate(gm.comms) for x in c}
top = sum(1 for c in gm.comms if len(c) >= 20); mat = np.zeros((3, top + 1)); subj_ix = {"biology": 0, "chemistry": 1, "physics": 2}; mapped = 0
for x in OL:
    cs = {ix_comm[c] for c in extract(x["stem"] + " " + x["key"]) if c in ix_comm}
    if cs: mapped += 1
    for c in cs: mat[subj_ix[x["subject"]], c if c < top else top] += 1
touched = len({ix_comm[c] for x in OL for c in extract(x["stem"] + " " + x["key"]) if c in ix_comm})
stems = [norm(x["stem"]) for x in OL]
X = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(stems); Sm = cosine_similarity(X); np.fill_diagonal(Sm, 0)
iu = np.argwhere(np.triu(Sm) >= 0.6); Rg = nx.Graph(); Rg.add_nodes_from(range(len(OL))); Rg.add_edges_from(map(tuple, iu))
cl = [c for c in nx.connected_components(Rg) if len(c) > 1]
same_key = sum(1 for i, j in iu if norm(OL[i]["key"]) == norm(OL[j]["key"]))
# bridging concepts between subjects
subj_of = defaultdict(Counter)
for x in OL:
    for c in extract(x["stem"] + " " + x["key"]): subj_of[c][x["subject"]] += 1
bridges = sorted([c for c in subj_of if len(subj_of[c]) == 3], key=lambda c: -sum(subj_of[c].values()))[:12]
out["olevel"] = dict(items=len(OL), by_subject=Counter(x["subject"] for x in OL), mapped=mapped, communities_touched=touched,
                     communities_total=len(gm.comms), matrix=mat.tolist(), near_dup_pairs=int(len(iu)), near_dup_clusters=len(cl),
                     items_in_clusters=int(sum(len(c) for c in cl)), near_dup_same_key=same_key, cross_subject_concepts=bridges,
                     n_cross_subject=sum(1 for c in subj_of if len(subj_of[c]) >= 2))

# ------------------------------------------------------------------ examples for the paper (amphibian items)
gm_names = gm.nodes
def suggest(key, stem, k=8):
    a = norm(key)
    if a not in gm.ix: return []
    it = dict(stem=stem, key=key, ds=[gm_names[0]], ctx="")
    R = item_scores(gm, [dict(stem=stem, key=key, ds=["__none__"], ctx="")]) if False else None
    ai = gm.ix[a]
    pk = np.log(gm.ppr([[ai]])[:, 0] + 1e-12); cos = gm.E @ gm.E[ai]
    s = (cos - cos.mean()) / cos.std() + 0.5 * (pk - pk.mean()) / pk.std() + 0.5 * (gm.comm == gm.comm[ai]) + 0.5 * (gm.ntok == gm.ntok[ai])
    s[ai] = -np.inf
    return [gm_names[i] for i in np.argsort(-s)[:k]]
out["examples"] = {"amphibians": suggest("amphibians", "What are the first organisms to invade land during evolution?"),
                   "skin": suggest("skin", "respiration through lungs and what else?"),
                   "evolution": suggest("evolution", "Amphibians are the first organisms to invade land during what?")}

out["graph"]["n_major_communities"] = top
json.dump(out, open(f"{OUT}/results_v2.json", "w"), indent=1, default=lambda o: dict(o) if isinstance(o, Counter) else str(o))

# ------------------------------------------------------------------ figures
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
# community map
keep = []; cm = {}
for ci, c in enumerate([c for c in gm.comms if len(c) >= 20][:12]):
    t = sorted(c, key=lambda x: gm.prd[x], reverse=True)[:10]; keep += t
    for x in t: cm[x] = ci
H = G.subgraph(keep).copy(); pos = nx.spring_layout(H, weight="weight", seed=SEED, k=0.55, iterations=200)
fig, ax = plt.subplots(figsize=(9, 7.2), dpi=220); pal = plt.get_cmap("tab20")
nx.draw_networkx_edges(H, pos, alpha=0.12, width=0.5, ax=ax)
mx = max(gm.prd[x] for x in H)
nx.draw_networkx_nodes(H, pos, node_color=[pal(cm[x] % 20) for x in H], node_size=[1800 * gm.prd[x] / mx + 25 for x in H], ax=ax, linewidths=0.3, edgecolors="#333")
lab = {x: x for x in sorted(H, key=lambda x: gm.prd[x], reverse=True)[:60]}
nx.draw_networkx_labels(H, pos, labels=lab, font_size=5.5, ax=ax); ax.axis("off"); fig.tight_layout()
fig.savefig(f"{OUT}/fig_concept_graph.png"); plt.close(fig)
# degree
fig, ax = plt.subplots(figsize=(4.6, 3.3), dpi=220)
ax.loglog(vals, cnts / cnts.sum(), "o", ms=2.5, color="#2b6cb0"); ax.set_xlabel("Degree k"); ax.set_ylabel("P(k)"); ax.grid(alpha=.3, which="both")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_degree.png"); plt.close(fig)
# MRR bar chart on three test sets
meths = ["Frequency", "WordNet co-hyponyms", "Co-occurrence (PPMI)", "Personalized PageRank", "Context PPR (stem)",
         "Graph embedding (SVD)", "Hybrid graph ranker", "LTR – non-graph features", "LTR – full (graph + non-graph)"]
sets = ["SciQ test", "MCQL test", "MCQL O-Level test"]; cols = ["#9aa5b1", "#4a90c2", "#e08a3c"]
fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=220); w = 0.27; y = np.arange(len(meths))
for k, s in enumerate(sets):
    mv = [out[s]["metrics"][m]["mrr"] for m in meths]
    ax.barh(y + (k - 1) * w, [v[0] for v in mv], w, xerr=[[v[0] - v[1] for v in mv], [v[2] - v[0] for v in mv]],
            color=cols[k], label=s, error_kw=dict(lw=0.6, capsize=1.5))
ax.set_yticks(y); ax.set_yticklabels(meths); ax.invert_yaxis(); ax.set_xlabel("Mean reciprocal rank (95% bootstrap CI)")
ax.legend(frameon=False, loc="lower right"); ax.grid(axis="x", alpha=.3); fig.tight_layout(); fig.savefig(f"{OUT}/fig_mrr.png"); plt.close(fig)
# O-level heatmap
fig, ax = plt.subplots(figsize=(7.2, 2.4), dpi=220)
M = mat / mat.sum(1, keepdims=True); im = ax.imshow(M, cmap="Blues", aspect="auto")
ax.set_yticks(range(3)); ax.set_yticklabels(["Biology", "Chemistry", "Physics"])
labs = [", ".join(sorted(c, key=lambda x: gm.prd[x], reverse=True)[:2]) for c in gm.comms[:top]]
ax.set_xticks(range(top + 1)); ax.set_xticklabels([f"C{i+1}\n{l}" for i, l in enumerate(labs)] + ["Other"], fontsize=5.2, rotation=0)
for i in range(3):
    for j in range(top + 1): ax.text(j, i, f"{100*M[i,j]:.0f}", ha="center", va="center", fontsize=5.5, color="white" if M[i, j] > .25 else "black")
fig.colorbar(im, ax=ax, fraction=0.02, label="share of item–community links"); fig.tight_layout(); fig.savefig(f"{OUT}/fig_olevel_heatmap.png"); plt.close(fig)
log("done")
