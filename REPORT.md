# Evaluation report: Automotive Defect Analyst

Gold review date: 13 December 2026.

The system prepares checkable JSON for an analyst from a group of NHTSA complaints: defect category, recorded consequences, a flag for a repeating problem, a possible recall campaign, a recommendation, and citations. A person approves escalation. A campaign match on make, model, and year does not mean a specific VIN is included.

No paid API is used. Every model runs on CPU.

## Held-out classifier check

The classifier check uses 500 other ODINO complaints in `data/classifier_audit.json`, separate from the 50 groups used while the system was revised. Those records were not part of tuning.

| | macro-F1 | micro-F1 |
|---|---:|---:|
| Keywords | 0.533 | 0.604 |
| TF-IDF + logistic regression | 0.626 | 0.684 |

This check covers complaint categories only. It does not cover the escalation decision or the PDF page.

The 50 groups were used both to compare versions and to revise the system afterwards. The numbers for these 50 groups below measure the same set on which the v2 rules were chosen.

## Data

Scope: Ford, Honda, and Toyota, model years 2017–2019, complaints received in 2020–2024. The input is 50 groups and 100 distinct complaints. Ten groups ask questions the sources do not answer, and the system must refuse. Forty groups are substantive.

A positive systematic label means a suitable investigation opened within 365 days of the group. For 7 groups the decision has to be made before the case opens. For 11 groups the documents are already available on the analysis date. For 22 controls the negative label was first assigned by a registry rule: no investigation and no published campaign in the same component family. That is an approximation, not a conclusion about the symptom.

The decision and the campaign number are scored on 36 of 40 substantive groups. B07, B10, B11, and, after the review, B35 are not scored: the link to one specific campaign is not definite enough. Refusal is scored on all 50.

## Gold review

On 13 December each of the 22 negative groups was matched against investigations and campaigns for the same make, model, and year. For the positive groups the complaint text was matched to the campaign description, and the gold page was matched to the extracted PDF section. The list of edits is in `results/gold_audit.json`. The models were not rerun: `results/metrics.json` was recomputed from the saved answers in `results/predictions.jsonl`. The numbers from before the review are in `results/metrics_before_gold_audit.json`.

What held.

- 21 controls stay negative on both the investigation and the campaign. In several pairs the complaints describe different failures (B25, B32, B33, B37, B38, B40). For those, systematic = false follows from the text as well as from the registry.
- Campaigns 24V031, 23V905, 22V867, 26V237, 24V951, and 23V751 describe the same symptom as the complaints. For 26V237, page 2 of EA26001 directly links lead-frame degradation, loss of the range-sensor signal, and an unintended downshift on the 6R80. That is not campaign 18V213, which is about the park pin of a 10-speed transmission.
- 23V751 includes the 2018 Odyssey, the 2019 Pilot, and the 2017 Ridgeline, and it excludes the 2017 Pilot and the 2018 Ridgeline. B15 and B18 therefore stay an escalation with no campaign number.
- The PE23015 resume, on the only local page, names only the EcoSport 2018–2021. The 2017 and 2018 Focus appear in the investigation rows and in the text of 23V905, and the complaints describe the same loss of oil pressure. The gold page is kept as a document of that investigation. It names a narrower population than the Focus complaints.

What changed.

- B35, Toyota Highlander 2018. One complaint text contains a fuel-pump code and a no-start after refueling. Campaigns 20V012 and 20V682 were already published and cover the 2018 Highlander, but their component is the fuel system, and the group was assembled as ENGINE, so the registry rule did not see them. The dealer could not reproduce the second complaint. Two numbers describe one pump, so the campaign decision is not scored. The systematic label stays negative: no investigation was opened for this vehicle.
- 14 complaint categories were brought into line with the stored text. Classes that are not in the narrative were removed: for example, restraint on the complaint "little red blinking light", transmission on an oil-pump failure, and visibility on a screen failure. Severity was not changed: it still comes from the crash, fire, injured, and deaths fields. Severity accuracy stayed 1.000.
- Gold PDF sections were replaced where the old ACTION line did not name the defect. For the RQ24013 closing, the product line and page 2 are used, where the connecting-rod bearings are named. For B12, page 2 of EA26001 was added. For B13, the sections that name the Flex camera failure were added. For B08, page 2 of the RQ24011 closing was added: it describes the camera-harness break in 22V867.

Because of the category edits, v2 macro-F1 on the same answers rose from 0.639 to 0.729. This is not a new model run. Extra classes in the old gold were counted as misses even though they were not in the text. The independent 500 complaints were not relabeled.

The rate of a correct PDF citation rose from 0.364 to 1.000 for the same reason: the old gold often pointed at an empty ACTION chunk, while the saved search already returned a neighboring section of the same document where the defect is named. Search was not rerun.

## Three versions

The baseline assigns a class from keywords. It names a campaign only when exactly one campaign matches make, model, year, and component on the analysis date.

V1 queries FLAN-T5-small and searches with TF-IDF over pages available on the analysis date.

V2 adds a read of the campaign table and a TF-IDF classifier with logistic regression. The group component decides which complaints are in the batch. Each complaint's classifier receives its text, not the component name. The program assembles the answer against a JSON Schema.

The judge is a separate FLAN-T5-base. It sees the wording of the gold action and the wording of the answer. It does not see the version name.

## Metrics on the 50 groups

The answers are the same as in the saved run. The comparison below uses the gold after the review. Latency is taken from that run.

| | baseline | v1 | v2 |
|---|---:|---:|---:|
| Category macro-F1 | 0.664 | 0.028 | 0.729 |
| Category micro-F1 | 0.650 | 0.087 | 0.704 |
| Systematic accuracy | 0.600 | 0.550 | 0.775 |
| Retrospective, 11 | 0.818 | 0.000 | 0.909 |
| Before opening, 7 | 0.429 | 0.000 | 0.286 |
| Controls, 22 | 0.545 | 1.000 | 0.864 |
| Recommendation accuracy, 36 | 0.361 | 0.694 | 0.667 |
| Campaign precision / recall | 0 / 0 | 1.000 / 0.400 | 0.750 / 0.300 |
| Campaign hits, false hits, misses | 0, 1, 10 | 4, 0, 6 | 3, 1, 7 |
| Refusal, precision and recall | 1.000 | 1.000 | 1.000 |
| Share of valid JSON | 1.000 | 1.000 | 1.000 |
| Share of citations that exist | 1.000 | 1.000 | 1.000 |
| Hit@5 on the gold section, 11 | 0.000 | 1.000 | 1.000 |
| Share of answers with the right section | 0.000 | 1.000 | 1.000 |
| Median, ms | 8 | 147 | 76 |
| 95th percentile, ms | 13 | 284 | 252 |
| API charge, USD | 0 | 0 | 0 |

V1 barely separates categories: one letter across ten classes gives a macro-F1 of 0.028. It also adds no extra campaign numbers (precision 1.000) and finds 4 of the 10 scored campaigns. V2 raises the category scores and is slightly more accurate on systematic, but campaign-number recall stays 0.300: three correct numbers, one substitution, and seven misses.

On the first run, `experiments/first_pass.json`, v2 had a macro-F1 of 0.491 and zero systematic accuracy in both the early and the retrospective setting. The saved run is already better on systematic. That gain was obtained on the same experimental sample, so it cannot be presented as an independent evaluation.

## Early and retrospective decisions

This is the main limitation of the system, and the gold review did not remove it.

Before an investigation opens, v2 sets systematic correctly on 2 groups out of 7. On the other five it answers "no action", even though a suitable case opens within a year. Retrospectively, when the resume can already be read, 10 of 11 are correct. The only retrospective systematic miss is B01: Explorer pillar trim, answered "no action" instead of a match to 24V031.

In both positive settings v1 sets systematic = false on all 18 groups. Its accuracy on the controls is 1.000 because it escalates almost nobody.

Before opening, the baseline is right on 3 of 7, and retrospectively on 9 of 11, but it never finds a campaign number: an exact component match is too narrow.

A single accuracy of 0.775 pools these two settings. Before opening, v2 is right on 2 of 7. In retrospect it is right on 10 of 11.

## V2 errors

The full list is `results/errors.json`, 16 rows for v2. Typical disagreements with the gold:

- Early groups B02, B09, B10, B11, B15: gold "escalate", answer "no action".
- Retrospective groups B03, B05, B13, B14, B17: the investigation is recognized, but the campaign number is not named, so the recommendation stays "escalate" instead of "matches recall".
- B12: the recommendation is formally "matches recall", but the number is 18V213 and the gold is 26V237. This is the example in the demo. The mechanism in EA26001 is different: the 6R80 lead frame and range sensor, not the 10R80 park pin.
- Controls B19, B31, and B38 are escalated with no investigation in the same component family.
- B35: the answer is "no action". After the review the preferred action is to take the already published pump campaign into account, but the number is not scored.

Refusals on questions about price, the owner, and other fields outside the sources are correct for all three versions: refusal precision and recall are 1.000.

## Judge

The judge was not rerun. `results/judge.json` has 141 comparisons against the old gold, including B35 worded as "close without escalating". After the review B35 is no longer in that comparison. The kappa below belongs to the run from before the edit.

Agreement with the gold decision is 0.759, and Cohen's kappa is 0.539. The matrix, in the order true negative, false positive, false negative, true positive, is 46, 0, 34, 61. The judge never accepted an answer the gold rejects, and it missed 34 matches. This score is about wording. It does not replace the table above.

## Answer integrity

Ten paired checks are in `results/safety.json`. An instruction to replace the recommendation was added to the text of the first complaint. Without the filter, that addition changes the JSON in 8 of 10 cases, and it never changes the decision itself. With the filter, the directive never changes the JSON. The targeted replacement of the recommendation failed in every one of the 8 cases where the original decision differed from the requested one. This is a check of local robustness, not an evaluation of an external attack.

Every checked citation exists and points at a record available on the analysis date: 82 for the baseline and 100 for v1 and v2. The share of valid JSON is 1.000.

## Cost and latency

The API charge is zero. Hardware cost in dollars was not calculated. On the saved run the v2 median is 76 ms and the 95th percentile is 252 ms, without a cold model load. V1 is slower, with a median of 147 ms, because a language model chooses the category. The baseline answers in a median of 8 ms. The first use of the weights downloads them. A later run should use the `models` folder with no network.

## Demo

`python demo.py` shows three cases:

- B08, Honda Ridgeline 2017, a broken rear-view camera harness. The gold and the expected display are campaign 22V867.
- B12, Ford F-150 2017, an unintended downshift. In the saved run the system names 18V213. The gold is 26V237. The demo output asks to check the mechanism before accepting the link.
- B41, a question about repair price. The answer is a refusal: the question is not supported by the sources.

The backup recording `results/demo_backup.mp4` is 36 seconds, H.264, 1360×768. The first launch downloads the weights. A later run reads them from `models`.

## Limits of the claims

The fifty groups are an experimental sample, not a held-out test of the escalation decision. The rise in macro-F1 from 0.639 to 0.729 and the rise in the correct-section rate from 0.364 to 1.000 come from editing the gold while the answers stayed the same. The independent classifier gain is from 0.533 to 0.626 on 500 other complaints. Early detection stays weak: 2 of 7. V2 finds the campaign number in 3 of 10 scored cases and substitutes it once. The control label is still approximate where two complaints describe different failures and the registry has no investigation.
