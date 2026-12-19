"""Re-create data/mcql/splits/{train,valid,test}.csv from data/mcql/raw/*.json.

Same de-duplication and stratified 80/10/10 split (by subject and level, seed 42) as code/gds_v2.py.
"""
import glob, json, os, re
from collections import defaultdict
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOK = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
norm = lambda s: " ".join(TOK.findall(str(s).lower()))

rng = np.random.default_rng(42); items, seen = [], set()
for f in sorted(glob.glob(os.path.join(ROOT, "data", "mcql", "raw", "*.json"))):
    base = os.path.basename(f)[5:-5]
    subj = base.split("-")[0].replace("chem", "chemistry"); lvl = "O-Level" if "olvl" in base else "General"
    for x in json.load(open(f)):
        k = norm(x["sentence"]) + "||" + norm(x["answer"])
        if k in seen or not x.get("distractors"): continue
        seen.add(k); d = list(x["distractors"])[:3] + ["", "", ""]
        items.append(dict(question=x["sentence"], correct_answer=x["answer"], distractor1=d[0], distractor2=d[1],
                          distractor3=d[2], subject=subj, level=lvl))
idx = np.arange(len(items)); rng.shuffle(idx); strata = defaultdict(list)
for i in idx: strata[(items[i]["subject"], items[i]["level"])].append(i)
splits = {"train": [], "valid": [], "test": []}
for ids in strata.values():
    n = len(ids); a, b = int(.8 * n), int(.9 * n)
    splits["train"] += ids[:a]; splits["valid"] += ids[a:b]; splits["test"] += ids[b:]
out = os.path.join(ROOT, "data", "mcql", "splits"); os.makedirs(out, exist_ok=True)
for k, v in splits.items():
    pd.DataFrame([items[i] for i in v]).to_csv(os.path.join(out, f"{k}.csv"), index=False); print(k, len(v))
