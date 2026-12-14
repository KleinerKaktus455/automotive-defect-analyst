# Automotive Defect Analyst

A teaching prototype for an automotive safety analyst. The input is a group of complaints about one make, model, model year, and component, together with an analysis date. The output is checkable JSON: a classification of each complaint, recorded consequences, a flag for a repeating problem, a possible recall campaign, a recommendation, and citations. A person decides whether to escalate. A campaign match at the model-and-year level does not establish that a specific VIN is covered.

## Run

Run the commands from the unpacked folder that contains this README. Tested on Linux, Python 3.12, CPU. No API key is required. The first install needs PyPI and Hugging Face. On first use the code downloads pinned weights and checks SHA-256. The weights stay in `models`. One demo needs the small model (about 95 MB). A full run with the judge needs both models (about 370 MB together). Saved results and the backup video are available as soon as the archive is unpacked.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python tools/audit.py
python demo.py
python evaluate.py --out run/final
```

The demo includes a correct link, a wrong link, and a refusal. One `evaluate.py` command compares three versions on the same inputs, runs the judge, and runs the paired safety checks. The saved author run is in `results`. To run one group and print the full JSON:

```bash
python analyst.py --case B08 --version v2
python analyst.py --case B41 --version baseline
```

## Layout

| File | Contents |
|---|---|
| Automotive_Defect_Analyst_01.ipynb | Standalone first iteration with the Honda pilot. The work-split plan at the end of the notebook is historical. The current system starts from `analyst.py`. |
| analyst.py, common.py | Search, read-only SQL, the ML tool, the local language model, and checks of the answer and citations |
| evaluate.py | Metrics, a separate judge, and the before/after comparison of the guard |
| tools/query_batch.py | Selects new complaints by question, vehicle, component, and date from the local official ZIP. Arguments are listed by `--help` |
| tools/prepare.py, tools/fit_classifier.py | Rebuilds the data, parses PDFs, and trains the classifier. Rebuilding with OCR needs Tesseract with English. The demo and the evaluation use the prepared index. |
| data/cases.json, data/complaints.json | 50 inputs and 100 distinct complaints. Custom inputs are accepted through `analyst.py --input` |
| data/gold.json, data/attacks.json | Working gold labels and ten paired integrity checks |
| data/pdfs, data/documents.json, data/chunks.json | 35 original PDFs, dates, URLs, hashes, and text chunks with document, page, and section |
| data/schema.json, data/sources.json, data/weights.json | Answer schema, sources, and versions |
| results/metrics.json, results/errors.json, results/predictions.jsonl | Headline numbers after the gold review, the error list, and individual answers |
| results/metrics_before_gold_audit.json, results/gold_audit.json | Numbers from before the 13 December 2026 review, and the list of gold edits |
| REPORT.md, slides/defense.html | Submission report and defense slides |
| results/traces.jsonl, results/judge.json, results/safety.json | Model calls, the judge check, and the guard experiment |
| data/classifier_audit.json, results/data_audit.json | An extra 500 complaints for classification, and the corpus checks |
| results/demo_backup.mp4 | Backup video of a demo that was actually run |

## Experiment

The baseline classifies texts by keywords. A separate linking baseline requires a single campaign with an exact match on make, model, year, and component. V1 uses FLAN-T5-small and TF-IDF search over pages available on the analysis date. V2 adds a SQL search for recall candidates and a TF-IDF plus logistic-regression classifier for complaint text. The group component is used to assemble the batch. When each complaint is classified, the input is its text. The result is limited to allowed choices and assembled by the program against a JSON Schema. A FLAN-T5-base judge scores whether the recommendation matches the gold action. Agreement with the labels, the confusion matrix, and kappa are stored separately. JSON validity measures the whole pipeline with constrained output.

The scope is Ford, Honda, and Toyota, model years 2017–2019, complaints received in 2020–2024. The complaint date and the document availability date limit what the system may see. Opening and closing dates stand in for the date the matching resume became available. The registry is a current snapshot. A positive label means a suitable investigation opened within a year of the complaint group. For 7 positive examples the decision is replayed before the investigation opened, and for 11 it is retrospective. For 22 controls the rule was: no investigation for that vehicle and component family. The control label is approximate. Another 10 requests ask questions the sources do not answer. For some cases the recall link is not definite enough, so the decision and the campaign are scored on 36 of 40 substantive examples. The fourth unscored case is B35: two fuel-pump campaigns describe the same symptom but sit outside the ENGINE component family. Category scoring uses 80 individual complaints.

The experimental sample was used for comparison and later revision. The first results are in `experiments/first_pass.json`. An extra classifier check on 500 separate ODI numbers was run after tuning on other records. It checks complaint categories only and was not changed for this submission: macro-F1 is 0.533 for keywords and 0.626 for the tuned classifier.

On 13 December 2026 the gold labels for the 50 groups were checked against the registry and the PDF text. The review is in `results/gold_audit.json`. The metrics in `results/metrics.json` were recomputed from the saved answers in `results/predictions.jsonl`. The models were not rerun. The numbers from before that review are in `results/metrics_before_gold_audit.json`. The judge and the safety check belong to the run from before the gold edit. On CPU there is no API charge. Hardware cost in dollars was not calculated.

## Before submission

1. The gold labels for the 50 groups were reviewed on 13 December 2026. The edits and caveats are in `results/gold_audit.json` and `REPORT.md`. These 50 groups were used while the system was being revised. The independent classifier check is 500 other complaints.
2. On the defense computer, download the models ahead of time, check a second run with no network, open `results/demo_backup.mp4`, and time `python demo.py`. The demo already contains a correct link, a wrong link, and a refusal.
3. The report is `REPORT.md`. The slides are in English in `slides/defense.html` and open in a browser with no network. Both files keep the early decision and the retrospective decision separate.
4. For the defense on 16 December, the code is frozen on 15 December. Instructors need access to the repository and a link to the slides.
