# Graph data science for distractor ranking and item-bank auditing (O/L Science AQG)

Data, code and results for the graph data science experiments in the manuscript
*"Curriculum-Adapted Automatic Question Generation for a National Science Examination: Combining Two-Stage Transformer Fine-Tuning with Graph Data Science for Distractor Ranking and Item-Bank Auditing"*.

The code builds a Science Concept Graph (PPMI-weighted concept co-occurrence), evaluates seven unsupervised distractor rankers and LambdaMART learning-to-rank models with and without graph features on SciQ, MCQL and the MCQL O-Level subset, and analyses O-Level items for topic coverage and near-duplicates.

## Repository layout

```
data/
  sciq/            SciQ train/valid/test (official release) + licence
  mcql/raw/        MCQL questions as released by Liang et al. (2018)
  mcql/splits/     de-duplicated MCQL items with the 80/10/10 split used in the paper (seed 42)
  ol_papers/       item-level annotations of O/L Science Paper I 2017–2022 (year, question number, subject,
                   concepts, communities), reference figure/table annotation (AI-assisted, verified by the authors) and computer vision flags;
                   item texts are not redistributed (Department of Examinations copyright)
code/
  gds_v2.py           all graph experiments (graph build, rankers, LTR, ablations, O-Level analysis, figures)
  make_mcql_splits.py re-creates data/mcql/splits from the raw MCQL files
  plot_mrr.py         Figure 4 (MRR comparison) from results/results_v2.json
  fig_framework.py    framework diagram (Figure 1)
  ol_ocr.sh           OCR of the O/L Science papers (PDFs from public past-paper sites)
  ol_parse.py         splits the OCR text into the 40 items of each Paper I
  ol_temporal.py      temporal analysis: subject classifier, topic composition, permutation tests,
                      Jensen–Shannon drift, Mann–Kendall/Sen trends, novelty, reuse, proxy comparison
  ol_blueprint.py     question-slot (positional blueprint) analysis and novelty null model
  cv_layout.py        computer vision: figure and table detection on the scanned pages (Otsu, morphology,
                      connected components, Tesseract text masking) and assignment to questions
  cv_analysis.py      evaluation against the reference annotation; visual share by year, subject, position, type, topic
  legacy/             first prototype of the graph pipeline (not used for the reported results)
results/
  results_v2.json  all numbers reported in the paper
  figures/         figures used in the paper
requirements.txt
```

## Datasets and licences

| Dataset | Size | Source | Licence |
|---|---|---|---|
| SciQ | 11,679 / 1,000 / 1,000 MCQs with support passages | Welbl, Liu & Gardner (2017), Allen Institute for AI | CC BY-NC 3.0 (see `data/sciq/license.txt`) |
| MCQL | 7,556 unique MCQs (biology, chemistry, physics; 3,623 O-Level) | Liang et al. (2018), https://github.com/harrylclc/LTR-DG (commit 8880511) | No licence stated by the original authors; redistributed here for research use only, with attribution |
| WordNet 3.0 | 82,115 noun synsets | Princeton University, via NLTK | WordNet 3.0 licence (not stored here; downloaded at run time) |

The G.C.E. O/L Science past papers are publicly available on past-paper websites but are copyrighted by the Department of Examinations, Sri Lanka, so only derived annotations are included; the OCR and parsing scripts regenerate the item texts from the PDFs.

All data in this repository are for non-commercial research use. If you use them, please cite the original dataset papers:

- Welbl, J., Liu, N. F., & Gardner, M. (2017). Crowdsourcing multiple choice science questions. *Proceedings of the 3rd Workshop on Noisy User-generated Text*, 94–106. https://doi.org/10.18653/v1/W17-4413
- Liang, C., Yang, X., Dave, N., Wham, D., Pursel, B., & Giles, C. L. (2018). Distractor generation for multiple choice questions using learning to rank. *Proceedings of the 13th Workshop on Innovative Use of NLP for Building Educational Applications*, 284–290. https://doi.org/10.18653/v1/W18-0533
- Miller, G. A. (1995). WordNet: A lexical database for English. *Communications of the ACM, 38*(11), 39–41.

## Reproducing the results

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet')"
python code/make_mcql_splits.py   # optional: rebuilds the MCQL split files
python code/gds_v2.py             # about 15 minutes on a laptop CPU; writes results/rerun/
python code/plot_mrr.py           # Figure 4

# temporal analysis of O/L papers (place the PDFs in data/ol_papers/pdf/ first)
bash code/ol_ocr.sh && python code/ol_parse.py
python code/ol_temporal.py && python code/ol_blueprint.py
python code/cv_layout.py && python code/cv_analysis.py   # needs data/ol_papers/img from ol_ocr.sh
```

All random seeds are fixed (42).

## Use of AI tools

A generative AI assistant (Claude, Anthropic) helped write the analysis code and prepare the initial figure/table annotation (`data/ol_papers/figure_annotation.json`). The authors reviewed and ran all code and verified the annotation against the original scans; they take full responsibility for the content.
