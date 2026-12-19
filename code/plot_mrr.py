"""Figure 4: MRR of every ranker on the three test sets (95% bootstrap CI), from results/results_v2.json."""
import json, os
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
out = json.load(open(os.path.join(ROOT, "results", "results_v2.json")))
meths = ["Frequency", "WordNet co-hyponyms", "Co-occurrence (PPMI)", "Personalized PageRank", "Context PPR (stem)",
         "Graph embedding (SVD)", "Hybrid graph ranker", "LTR – non-graph features", "LTR – full (graph + non-graph)"]
sets = ["SciQ test", "MCQL test", "MCQL O-Level test"]; cols = ["#9aa5b1", "#4a90c2", "#e08a3c"]
fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=220); w = .27; y = np.arange(len(meths))
for k, s in enumerate(sets):
    mv = [out[s]["metrics"][m]["mrr"] for m in meths]
    ax.barh(y + (k - 1) * w, [v[0] for v in mv], w, xerr=[[v[0] - v[1] for v in mv], [v[2] - v[0] for v in mv]],
            color=cols[k], label=s, error_kw=dict(lw=.6, capsize=1.5))
ax.set_yticks(y); ax.set_yticklabels(meths); ax.invert_yaxis(); ax.set_xlabel("Mean reciprocal rank (95% bootstrap CI)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3); ax.grid(axis="x", alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "results", "figures", "fig_mrr.png"))
print("saved results/figures/fig_mrr.png")
