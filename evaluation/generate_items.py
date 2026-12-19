"""Generate the items for the expert rating study with the student's fine-tuned T5 models.

Usage:
  python generate_items.py --passages passages.txt --model_b ./t5_mcq_fast_updated \
      [--model_a ./t5_mcq_fast] [--n 50] --out items_for_rating.csv
passages.txt: one O/L textbook passage (or chunk) per line, not used in training.
Writes a shuffled, anonymised CSV: raters never see which model produced an item.
"""
import argparse, csv, random, re
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

PROMPT = """Generate ONE multiple-choice question from the text below.
Rules:
- Generate exactly 4 options
- Options must be different
- Clearly indicate the correct answer
- Follow the format strictly
Format:
Question: <question>
Option1: <option>
Option2: <option>
Option3: <option>
Option4: <option>
CorrectAnswer: OptionX
Text:
{chunk}
"""

def generate(model_dir, chunks):
    tok = AutoTokenizer.from_pretrained(model_dir); m = AutoModelForSeq2SeqLM.from_pretrained(model_dir).eval()
    outs = []
    for c in chunks:
        x = tok(PROMPT.format(chunk=c), return_tensors="pt", truncation=True, max_length=256)
        with torch.no_grad():
            y = m.generate(**x, max_length=220, num_beams=5, repetition_penalty=1.6, no_repeat_ngram_size=3, early_stopping=True)
        outs.append(tok.decode(y[0], skip_special_tokens=True))
    return outs

def parse(t):
    q = re.search(r"Question:\s*(.*?)(?=Option1:|CorrectAnswer:|$)", t, re.S)
    opts = re.findall(r"Option\d:\s*(.*?)(?=Option\d:|CorrectAnswer:|$)", t, re.S)
    k = re.search(r"CorrectAnswer:\s*(.*)", t)
    return (q.group(1).strip() if q else t.strip()), [o.strip() for o in opts], (k.group(1).strip() if k else "")

ap = argparse.ArgumentParser()
ap.add_argument("--passages", required=True); ap.add_argument("--model_b", required=True); ap.add_argument("--model_a")
ap.add_argument("--n", type=int, default=50); ap.add_argument("--out", default="items_for_rating.csv"); ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args(); random.seed(a.seed)
chunks = [l.strip() for l in open(a.passages, encoding="utf-8") if l.strip()]
chunks = random.sample(chunks, min(a.n, len(chunks)))
rows = []
for name, d in [("B", a.model_b)] + ([("A", a.model_a)] if a.model_a else []):
    for c, t in zip(chunks, generate(d, chunks)):
        q, opts, k = parse(t); rows.append(dict(passage=c, question=q, options=" | ".join(opts), key=k, raw=t, model=name))
random.shuffle(rows)
with open(a.out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["item_id", "passage", "question", "options", "key", "raw", "model"]); w.writeheader()
    for i, r in enumerate(rows, 1): w.writerow(dict(item_id=f"Q{i:03d}", **r))
print("wrote", len(rows), "items to", a.out, "- give raters the sheet WITHOUT the 'model' and 'raw' columns")
