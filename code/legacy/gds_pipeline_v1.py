"""Graph data science pipeline for the AQG manuscript.

Builds a Science Concept Graph (SCG) from SciQ (and optionally the Sri Lankan
O/L dataset), runs graph analytics (centrality, Louvain communities), evaluates
graph-based distractor ranking against SciQ gold distractors, and (if O/L data
is given) analyses curriculum coverage and question redundancy.

Usage:
  python gds_pipeline.py --sciq DIR [--ol OL_SciQ_dataset.csv] --out OUTDIR
SciQ files: train/validation/test as .parquet or train/valid/test as .json
"""
import argparse, json, math, os, re, random
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import networkx as nx
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SEED = 42
random.seed(SEED); np.random.seed(SEED)
STOP = set("""a an the of and or in on to for by with from at as is are was were be
been being this that these those it its into than then which what who whom whose
how why when where all any some no not only other such same each both more most
very can could may might will would should do does did has have had""".split())
TOK = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def norm(s):
    return " ".join(TOK.findall(str(s).lower()))


def load_sciq(d):
    out = {}
    for split, alts in {"train": ["train"], "validation": ["validation", "valid"],
                        "test": ["test"]}.items():
        for a in alts:
            for ext in (".parquet", ".json"):
                p = os.path.join(d, a + ext)
                if not os.path.exists(p):
                    p2 = [f for f in os.listdir(d) if f.startswith(a) and f.endswith(ext)]
                    p = os.path.join(d, p2[0]) if p2 else None
                if p and os.path.exists(p):
                    out[split] = pd.read_parquet(p) if ext == ".parquet" else pd.read_json(p)
                    break
            if split in out:
                break
    return out


def concept_vocab(frames):
    cnt = Counter()
    for df in frames:
        for c in ["correct_answer", "distractor1", "distractor2", "distractor3"]:
            for v in df[c].map(norm):
                if v and v not in STOP and len(v) > 1 and len(v.split()) <= 4 and not v.isdigit():
                    cnt[v] += 1
    return cnt


def extract(text, vocab, maxn=4):
    toks = TOK.findall(str(text).lower())
    found = set()
    for n in range(1, maxn + 1):
        for i in range(len(toks) - n + 1):
            g = " ".join(toks[i:i + n])
            if g in vocab:
                found.add(g)
    return found


def build_graph(rows, vocab):
    """rows: iterable of (answer, text). Co-occurrence of concepts within a
    supporting passage; PPMI edge weights."""
    node_cnt, pair_cnt, ndocs = Counter(), Counter(), 0
    for ans, text in rows:
        cs = extract(text, vocab)
        a = norm(ans)
        if a in vocab:
            cs.add(a)
        if len(cs) < 2:
            continue
        ndocs += 1
        cs = sorted(cs)
        node_cnt.update(cs)
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                pair_cnt[(cs[i], cs[j])] += 1
    G = nx.Graph()
    for (u, v), c in pair_cnt.items():
        pmi = math.log((c * ndocs) / (node_cnt[u] * node_cnt[v]))
        if pmi > 0:
            G.add_edge(u, v, weight=pmi, count=c)
    for n in G.nodes:
        G.nodes[n]["df"] = node_cnt[n]
    return G, ndocs


def ppr_matrix_vec(A_norm, idx, alpha=0.15, iters=30):
    n = A_norm.shape[0]
    e = np.zeros(n); e[idx] = 1.0
    x = e.copy()
    for _ in range(iters):
        x = (1 - alpha) * (A_norm.T @ x) + alpha * e
    return x


def evaluate_distractors(G, test, freq, out):
    nodes = list(G.nodes); ix = {n: i for i, n in enumerate(nodes)}
    A = nx.to_scipy_sparse_array(G, nodelist=nodes, weight="weight", format="csr").astype(float)
    deg = np.asarray(A.sum(axis=1)).ravel(); deg[deg == 0] = 1
    A_norm = sp.diags(1 / deg) @ A
    k = min(128, len(nodes) - 2)
    emb = TruncatedSVD(n_components=k, random_state=SEED).fit_transform(A)
    emb /= (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    comm = {}
    for ci, c in enumerate(nx.community.louvain_communities(G, weight="weight", seed=SEED)):
        for n in c:
            comm[n] = ci
    logf = np.array([math.log1p(freq.get(n, 0)) for n in nodes])
    ntok = np.array([len(n.split()) for n in nodes])

    def z(v):
        s = v.std();
        return (v - v.mean()) / (s if s > 0 else 1)

    methods = ["Frequency", "Co-occurrence", "Personalized PageRank",
               "Graph embedding (SVD)", "Hybrid graph ranker"]
    res = {m: {"r10": [], "r50": [], "mrr": [], "hit10": []} for m in methods}
    covered = 0
    for _, r in test.iterrows():
        a = norm(r.correct_answer)
        gold = {norm(r[c]) for c in ["distractor1", "distractor2", "distractor3"]} - {a}
        gold = {g for g in gold if g in ix}
        if a not in ix or not gold:
            continue
        covered += 1
        ai = ix[a]
        row = A[[ai], :].toarray().ravel()
        ppr = ppr_matrix_vec(A_norm, ai)
        cos = emb @ emb[ai]
        same_c = np.array([1.0 if comm.get(n) == comm.get(a) else 0.0 for n in nodes])
        tokm = (ntok == ntok[ai]).astype(float)
        scores = {
            "Frequency": logf.copy(),
            "Co-occurrence": row,
            "Personalized PageRank": ppr,
            "Graph embedding (SVD)": cos,
            "Hybrid graph ranker": z(cos) + 0.5 * z(np.log(ppr + 1e-9)) + 0.3 * z(logf)
                                   + 0.5 * same_c + 0.5 * tokm,
        }
        for m, s in scores.items():
            s = s.astype(float).copy(); s[ai] = -np.inf
            order = np.argsort(-s)
            rank = np.empty(len(order), int); rank[order] = np.arange(1, len(order) + 1)
            gr = sorted(rank[ix[g]] for g in gold)
            res[m]["r10"].append(sum(x <= 10 for x in gr) / len(gold))
            res[m]["r50"].append(sum(x <= 50 for x in gr) / len(gold))
            res[m]["mrr"].append(1 / gr[0])
            res[m]["hit10"].append(1.0 if gr[0] <= 10 else 0.0)
    summary = {"evaluated_items": covered, "test_items": len(test), "candidates": len(nodes)}
    rng = np.random.default_rng(SEED)
    for m in methods:
        d = {}
        for key in ["r10", "r50", "mrr", "hit10"]:
            v = np.array(res[m][key])
            boots = [rng.choice(v, len(v)).mean() for _ in range(1000)]
            d[key] = [float(v.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
        summary[m] = d
    # paired comparison hybrid vs frequency (sign test on MRR)
    h, f = np.array(res["Hybrid graph ranker"]["mrr"]), np.array(res["Frequency"]["mrr"])
    from scipy.stats import wilcoxon
    try:
        summary["wilcoxon_hybrid_vs_freq_p"] = float(wilcoxon(h, f).pvalue)
        e = np.array(res["Graph embedding (SVD)"]["mrr"])
        summary["wilcoxon_hybrid_vs_embedding_p"] = float(wilcoxon(h, e).pvalue)
    except Exception as ex:
        summary["wilcoxon_error"] = str(ex)
    return summary, comm


def graph_stats(G, comm, out):
    lcc = G.subgraph(max(nx.connected_components(G), key=len))
    pr = nx.pagerank(G, weight="weight")
    bc = nx.betweenness_centrality(lcc, k=min(500, lcc.number_of_nodes()), seed=SEED)
    comms = defaultdict(list)
    for n, c in comm.items():
        comms[c].append(n)
    Q = nx.community.modularity(G, list(map(set, comms.values())), weight="weight")
    degs = np.array([d for _, d in G.degree()])
    stats = {
        "nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
        "density": nx.density(G), "lcc_nodes": lcc.number_of_nodes(),
        "components": nx.number_connected_components(G),
        "mean_degree": float(degs.mean()), "median_degree": float(np.median(degs)),
        "max_degree": int(degs.max()),
        "avg_clustering": nx.average_clustering(G, weight=None),
        "communities": len(comms), "modularity": Q,
        "top_pagerank": sorted(pr, key=pr.get, reverse=True)[:15],
        "top_betweenness": sorted(bc, key=bc.get, reverse=True)[:15],
    }
    big = sorted(comms.values(), key=len, reverse=True)
    stats["community_sizes_top10"] = [len(c) for c in big[:10]]
    stats["community_top_concepts"] = [sorted(c, key=lambda n: pr[n], reverse=True)[:8] for c in big[:10]]
    try:  # degree-distribution power-law slope (log-log fit on tail)
        vals, cnts = np.unique(degs, return_counts=True)
        m = vals >= 3
        slope = np.polyfit(np.log(vals[m]), np.log(cnts[m]), 1)[0]
        stats["degree_loglog_slope"] = float(slope)
    except Exception:
        pass
    return stats, pr, big


def figures(G, pr, big, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Fig A: community-level map (top 12 communities, top 10 concepts each)
    keep = []
    for c in big[:12]:
        keep += sorted(c, key=lambda n: pr[n], reverse=True)[:10]
    H = G.subgraph(keep).copy()
    cmap = {}
    for ci, c in enumerate(big[:12]):
        for n in c:
            cmap[n] = ci
    pos = nx.spring_layout(H, weight="weight", seed=SEED, k=0.6)
    fig, ax = plt.subplots(figsize=(10, 8), dpi=200)
    pal = plt.get_cmap("tab20")
    nx.draw_networkx_edges(H, pos, alpha=0.15, width=0.6, ax=ax)
    nx.draw_networkx_nodes(H, pos, node_color=[pal(cmap[n] % 20) for n in H],
                           node_size=[3000 * pr[n] / max(pr.values()) + 30 for n in H], ax=ax)
    lab = {n: n for n in sorted(H, key=lambda n: pr[n], reverse=True)[:45]}
    nx.draw_networkx_labels(H, pos, labels=lab, font_size=6, ax=ax)
    ax.axis("off"); fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_concept_graph.png")); plt.close(fig)
    # Fig B: degree distribution
    degs = np.array([d for _, d in G.degree()])
    vals, cnts = np.unique(degs, return_counts=True)
    fig, ax = plt.subplots(figsize=(5, 3.6), dpi=200)
    ax.loglog(vals, cnts / cnts.sum(), "o", ms=3)
    ax.set_xlabel("Degree k"); ax.set_ylabel("P(k)"); ax.grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_degree.png")); plt.close(fig)


def ol_analysis(ol, G, comm, big, out):
    """Coverage of O/L items over SciQ-derived communities + redundancy graph."""
    vocab = set(G.nodes)
    cid = {n: i for i, c in enumerate(big) for n in c}
    hits = Counter(); mapped = 0
    text_col = "support" if "support" in ol.columns else "question"
    for _, r in ol.iterrows():
        cs = extract(str(r.get("question", "")) + " " + str(r.get(text_col, "")) + " " +
                     str(r.get("correct_answer", "")), vocab)
        if cs:
            mapped += 1
            for c in {cid[n] for n in cs if n in cid}:
                hits[c] += 1
    q = ol["question"].astype(str).map(norm).tolist()
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit_transform(q)
    S = cosine_similarity(X)
    np.fill_diagonal(S, 0)
    R = nx.Graph()
    R.add_nodes_from(range(len(q)))
    th = 0.6
    iu = np.argwhere(np.triu(S) >= th)
    R.add_edges_from(map(tuple, iu))
    clusters = [c for c in nx.connected_components(R) if len(c) > 1]
    res = {"ol_items": len(ol), "ol_items_mapped_to_graph": mapped,
           "communities_touched": len(hits), "communities_total": len(big),
           "top_communities_by_ol_items": hits.most_common(10),
           "redundancy_threshold": th, "near_duplicate_pairs": int(len(iu)),
           "near_duplicate_clusters": len(clusters),
           "items_in_duplicate_clusters": int(sum(len(c) for c in clusters))}
    if "year" in ol.columns:
        yrs = ol["year"].tolist(); cross = sum(1 for i, j in iu if yrs[i] != yrs[j])
        res["cross_year_duplicate_pairs"] = cross
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sciq", required=True); ap.add_argument("--ol"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    d = load_sciq(a.sciq)
    tr = pd.concat([d["train"], d.get("validation", d["train"].iloc[:0])])
    te = d["test"]
    freq = concept_vocab([tr])
    vocab = set(freq)
    G, nd = build_graph(zip(tr.correct_answer, tr.support.fillna("") + " " + tr.question), vocab)
    G.remove_nodes_from([n for n in list(G) if G.degree(n) == 0])
    summary, comm = evaluate_distractors(G, te, freq, a.out)
    stats, pr, big = graph_stats(G, comm, a.out)
    stats["passages_used"] = nd; stats["vocab_size"] = len(vocab)
    figures(G, pr, big, a.out)
    res = {"graph": stats, "distractor_eval": summary}
    if a.ol:
        res["ol"] = ol_analysis(pd.read_csv(a.ol), G, comm, big, a.out)
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(res, f, indent=2, default=str)
    print(json.dumps(res, indent=2, default=str)[:6000])


if __name__ == "__main__":
    main()
