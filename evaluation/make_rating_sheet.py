"""Turn items_for_rating.csv into one blank rating sheet per expert (model column removed)."""
import csv, sys
src = sys.argv[1] if len(sys.argv) > 1 else "items_for_rating.csv"; raters = int(sys.argv[2]) if len(sys.argv) > 2 else 3
items = list(csv.DictReader(open(src, encoding="utf-8")))
cols = ["item_id", "passage", "question", "options", "key", "grammar_1to5", "accuracy_1to5", "relevance_1to5",
        "curriculum_alignment_1to5", "distractor_quality_1to5", "bloom_level", "usable_after_edit_yes_no", "comment"]
for r in range(1, raters + 1):
    with open(f"rating_sheet_rater{r}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for it in items: w.writerow({k: it.get(k, "") for k in cols[:5]})
print("created", raters, "rating sheets")
