# Expert rating study and automatic metrics (to be run by the authors)

These scripts produce the evaluation of generated questions that reviewers usually request.
They need the fine-tuned T5 model folders (`t5_sciq_local_model`, `t5_mcq_fast_updated`), which are not in this repository.

## 1. Automatic metrics (about 30–60 min on CPU)
```bash
pip install transformers torch evaluate sacrebleu rouge_score bert_score
python auto_metrics.py --sciq ../data/sciq/valid.json --model ./t5_mcq_fast --model ./t5_mcq_fast_updated
```
Reports BLEU, ROUGE-L and BERTScore for pre-trained T5-small (Baseline), Model A and Model B.

## 2. Expert rating study
**Design.** 50 unseen O/L textbook passages → one item per passage from Model B (and optionally Model A, giving 100 items).
Three O/L Science experts (e.g., experienced teachers or paper markers) rate every item independently, without knowing which model produced it.

**Criteria (1 = very poor … 5 = excellent):** grammar, scientific accuracy, relevance to the passage, alignment with the O/L syllabus, distractor quality.
Also record the Bloom level (remember / understand / apply / analyse) and whether the item is usable after minor edits (yes/no).

**Steps**
```bash
python generate_items.py --passages passages.txt --model_b ./t5_mcq_fast_updated --model_a ./t5_mcq_fast --n 50
python make_rating_sheet.py items_for_rating.csv 3     # one sheet per expert
# experts fill rating_sheet_rater1.csv ... rater3.csv (open in Excel)
pip install krippendorff
python analyse_ratings.py items_for_rating.csv rating_sheet_rater1.csv rating_sheet_rater2.csv rating_sheet_rater3.csv
```
Report: mean (SD) per criterion and model, % of ratings ≥ 4, % usable after minor edits, and Krippendorff's α (ordinal) per criterion.
Obtain the experts' consent to be acknowledged, and keep their individual ratings anonymous.
