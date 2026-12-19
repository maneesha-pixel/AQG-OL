#!/usr/bin/env bash
# OCR the English-medium O/L Science papers. Put the PDFs in data/ol_papers/pdf/ named 2017.pdf, 2018.pdf, 2019.pdf, 2021.pdf, 2022.pdf
# (public past papers; not redistributed here). Requires poppler-utils and tesseract.
set -e; cd "$(dirname "$0")/../data/ol_papers"; mkdir -p img txt
for y in 2017 2018 2019 2021 2022; do
  pdftoppm -r 300 -gray -png pdf/$y.pdf img/$y
  for f in img/$y-0[1-5].png; do tesseract "$f" "txt/$(basename "$f" .png)" --psm 6 -l eng >/dev/null 2>&1; done
done
echo "OCR text written to data/ol_papers/txt"
