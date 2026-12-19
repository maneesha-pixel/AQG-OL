"""BLEU, ROUGE-L and BERTScore of the generator(s) on the SciQ validation split.

Usage: python auto_metrics.py --sciq ../data/sciq/valid.json --model ./t5_sciq_local_model [--model ./t5_mcq_fast_updated] [--n 1000]
Input format matches Stage 1 training: 'generate_question: context: <support> answer: <answer>'.
"""
import argparse, json, torch, evaluate
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
ap = argparse.ArgumentParser(); ap.add_argument("--sciq", required=True); ap.add_argument("--model", action="append", required=True); ap.add_argument("--n", type=int, default=1000)
a = ap.parse_args(); data = json.load(open(a.sciq))[: a.n]
src = [f"generate_question: context: {d['support']} answer: {d['correct_answer']}" for d in data]; ref = [d["question"] for d in data]
bleu, rouge, bert = evaluate.load("sacrebleu"), evaluate.load("rouge"), evaluate.load("bertscore")
for md in ["t5-small"] + a.model:
    tok = AutoTokenizer.from_pretrained(md); m = AutoModelForSeq2SeqLM.from_pretrained(md).eval(); hyp = []
    for i in range(0, len(src), 16):
        x = tok(src[i:i + 16], return_tensors="pt", padding=True, truncation=True, max_length=256)
        with torch.no_grad(): y = m.generate(**x, max_length=64, num_beams=4)
        hyp += tok.batch_decode(y, skip_special_tokens=True)
    b = bleu.compute(predictions=hyp, references=[[r] for r in ref])["score"]
    r = rouge.compute(predictions=hyp, references=ref)["rougeL"]
    f = sum(bert.compute(predictions=hyp, references=ref, lang="en")["f1"]) / len(hyp)
    print(f"{md:35s} BLEU {b:6.2f}  ROUGE-L {100*r:6.2f}  BERTScore-F1 {100*f:6.2f}")
