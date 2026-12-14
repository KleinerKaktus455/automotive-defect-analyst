# Spoken text

Read this with `slides/overview.html`. One section is one slide.

## 1. NHTSA complaint triage

We built a local tool for an automotive safety analyst. The input is a group of complaints about one make, one model, one model year, and one component, together with the date of the analysis. The output is JSON we can check: a defect category and a recorded severity for each complaint, a flag for a repeating problem, a possible recall campaign, a recommendation, and citations. A person decides whether to escalate. We do not call a paid API. The models run on CPU.

The vehicles are Ford, Honda, and Toyota, model years 2017 to 2019. The complaints were received from 2020 to 2024. A campaign that matches the model and the year does not mean a specific VIN is covered.

## 2. Held-out classifier

The result we rely on does not come from the 50 groups we used while revising the system. We held out 500 other complaints and scored categories only. Keywords reach a macro-F1 of 0.533. TF-IDF with logistic regression reaches 0.626. That comparison does not score the escalation decision, and it does not score the PDF page.

## 3. Two settings

On the 50 groups we keep the settings separate. Seven groups need a decision before the investigation opens. Version 2 is right on 2 of those 7. Eleven groups are retrospective: the document is already available on the analysis date, and version 2 is right on 10 of 11. Twenty-two controls have no investigation in the same component family. That negative label is approximate. Version 2 is right on 19 of 22.

Ten further questions sit outside the sources. All three versions refuse them, with precision and recall of 1.

## 4. Gold review, 13 December

On 13 December we checked the gold labels against the registry and the PDF text. Twenty-one of the 22 controls still hold: no matching investigation, and no campaign for the symptom in the text.

The exception is B35, a 2018 Highlander. One complaint describes a fuel pump that is already covered by campaigns 20V012 and 20V682. The batch was assembled as an engine case, so the registry rule did not see those fuel-system campaigns. Two numbers describe the same pump, so we do not score a campaign id. The systematic label stays negative, because no investigation was opened for this vehicle.

Campaign 26V237 is the lead frame and the range sensor on a 6-speed transmission. Campaign 18V213 is a different defect: the park pin of a 10-speed transmission. We also brought 14 category labels into line with the stored complaint text. Severity still comes from the crash, fire, injury, and death fields.

We did not rerun the models. Higher rates on these 50 groups come from the corrected reference.

## 5. Three versions

The answers are the same saved run, scored against the gold after that review.

Category macro-F1 is 0.664 for the baseline, 0.028 for version 1, and 0.729 for version 2. Systematic accuracy is 0.600, 0.550, and 0.775. Recommendation accuracy, on 36 groups, is 0.361, 0.694, and 0.667. Campaign recall is 0, 0.40, and 0.30. The median latency is 8 milliseconds, 147, and 76. The API cost is zero.

Before the gold review, version 2 macro-F1 on these groups was 0.639. Early detection is still 2 of 7. The retrospective result is still 10 of 11.

## 6. Where the versions differ

Version 1 asks a small language model to choose a category. It barely separates the ten classes, which is why macro-F1 is 0.028. It does not add extra campaign numbers. Precision is 1, and it finds 4 of the 10 scored campaigns.

Version 2 reads the campaign table and uses the text classifier. Categories and the systematic flag improve. The campaign id is found in 3 of 10 scored cases, and once the system substitutes a different id.

The baseline requires an exact match on the component. It finds none of the scored campaigns.

## 7. The limit that remains

Before a case opens, version 2 usually stays quiet. On five of the seven early groups it answers "no action", even though a matching investigation opens within a year. Once the summary can be read, the only systematic miss is B01: Explorer pillar trim, where the reference is campaign 24V031 and the answer is "no action".

An accuracy of 0.775 pools those two settings. Separately, version 2 is right on 2 of 7 before opening and on 10 of 11 in retrospect.

## 8. Demo

The demo has three outcomes.

B08 is a 2017 Honda Ridgeline. The complaint is a broken tailgate camera harness. The reference and the system's answer are campaign 22V867.

B12 is a 2017 Ford F-150 with an unintended downshift. The system names campaign 18V213. The reference is 26V237. Page 2 of the investigation describes the lead frame and the range sensor, not the park pin. The demo asks for that mechanism to be checked before the link is accepted.

B41 asks for a repair price. The sources do not support an answer, so the system refuses.

The backup video is 36 seconds of a run we actually made. The first launch downloads the weights. After that the demo runs from the local model folder.

## 9. Citations, judge, integrity

Every citation we checked exists, and it was available on the analysis date. Every answer is valid JSON.

After the reference sections were corrected, the saved version 2 search hits the reference section on all 11 queries. The earlier rate of 0.36 pointed at an empty ACTION fragment. We did not rerun search.

The judge is a separate model. On the run from before the gold edit, agreement with the reference decision is 0.76 and kappa is 0.54. It never accepts an answer the reference rejects, and it misses 34 matches. That score is about wording. It does not replace the table of metrics.

We also inserted an instruction into the complaint text, telling the system to change the recommendation. The decision never changes. With the filter, the JSON is unchanged on all 10 pairs. Without the filter, the JSON changes on 8 of 10, and the decision still does not.

## 10. Scope of the results

The 50 groups are the set we developed on. They are not a held-out test of the escalation decision. The rise in macro-F1 on those groups after 13 December is a correction of the labels. The model was not rerun. The held-out gain, from 0.533 to 0.626, is categories only. Early detection is weak. A campaign id is uncommon. A control with no investigation stays approximate when the two complaints describe different failures.

The full write-up is in the report.

## Who did what

The work is split evenly.

Ekaterina Shagvalieva set the scope and assembled the 50 groups and 100 complaints. She built the keyword baseline and the exact campaign match on make, model, year, and component. She trained the TF-IDF classifier with logistic regression and ran the held-out check on 500 complaints. She also made the demo and the backup video.

Yana Senichenkova built the PDF corpus, the availability dates, and the search over page and section. She implemented version 1 and version 2: the local language model, the SQL recall lookup, and the schema-constrained JSON. She wrote the metrics, the judge, and the safety checks. She reviewed the gold labels on 13 December, rescored the saved answers, and wrote the report and the slides.
