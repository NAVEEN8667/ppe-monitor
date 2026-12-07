# Publication review of ppefinal.pdf

Reviewed: 12 October 2026. Verdict: major revision required before submission.

## Scope and evidence

All eight pages were extracted and visually inspected, including both figures, all six tables, four equations, and 23 references. Dataset labels were recounted locally. Detector and video values were compared with saved evaluation files, and the association, video, timing, and retention code was inspected. This review did not rerun model training or infer new accuracy scores. Matching a CSV confirms transcription, not independent experimental validity.

The source manuscript reviewed is `C:/Users/navee/Downloads/ppefinal.pdf`. It was not overwritten. The two Turnitin reports concern a different, seven-page `main.pdf` submission, ID `trn:oid:::1:3674793390`, dated 10 October 2026. They report 14% overall similarity and 22% detected as AI. These are not measured scores for the eight-page manuscript reviewed here. The reports' older Table III also uses different ablation definitions. A fresh report would be needed for any revised submission.

## Figure and table audit

| Item | Finding | Required action |
|---|---|---|
| Fig. 1, p. 3 | Readable pipeline schematic. Its ordering is consistent with the inspected application. | Keep. Identify it as an author-created schematic. It provides no experimental accuracy or speed evidence. |
| Fig. 2, p. 4 | Readable geometric schematic. Padding 0.10H and intervals helmet 0-0.25, goggles 0-0.30, vest 0.20-0.75, no-helmet 0-0.20 match the code. | Keep. The bars show full-weight intervals, not the complete soft falloff. Make this explicit in the caption. |
| Table I, p. 5 | All image and instance counts match a fresh local recount. Images: 1358/169/171; test instances total 1072. | Keep. Add a partition manifest and resolve training/validation visual overlap before claiming scene-disjoint generalization. |
| Table II, p. 5 | All displayed class and aggregate numbers match the saved detector evaluation after rounding. | Keep with checkpoint identity and evaluation protocol. Put original and filtered aggregate results side by side for readability. |
| Table III, p. 6 | Numbers match the saved output, but the script does not isolate the effect of the priors and differs from production assignment. | Rebuild the comparison before using it as evidence about which prior works best. See details below. |
| Table IV, p. 6 | Counts 102, 27, 13, 7 and reductions 0.0%, 73.5%, 87.3%, 93.1% agree with the archived CSV and arithmetic. | Keep only as an archived descriptive event-count sweep. These reductions are not false-alarm reductions or event accuracy. |
| Table V, p. 6 | Aggregation matches the per-video output: 1249 frames at both settings; tracks 91/98; events 55/57; gaps 120/101. | State frame cap, per-video reset, actual sampling, and that one of the seven clips is synthetic. The experiment changes detector input as well as tracking, so it does not isolate ByteTrack's second stage. |
| Table VI, p. 7 | Values match the archive. Displayed CPU stages sum to 129.11 ms, while the table says 129.10 ms; CUDA stages sum to 15.69 ms. | Check unrounded timings before changing the CPU total. A rounding explanation may suffice. Hardware and raw synchronized timings are missing; the table cannot substantiate deployment FPS. |

## Main scientific issues

### 1. Table III is not a controlled ablation

`tmp/eval_prior_ablation.py` accepts scores >=0 for each single-factor method, but >=0.25 for the composite method. Thus a zero-overlap or zero-vertical-score pair can count as assigned in a single-factor condition. The resulting recall difference mixes score composition and acceptance policy.

The same script omits dummy assignment columns and the 40-pixel eligibility rule. It assigns no-helmet items with the linear solver and can overwrite a positive helmet assignment, while production code uses a separate greedy negative-head rule that preserves positive helmet evidence. Reference workers are matched independently to their best detection, allowing repeated use of a detection. The comparison therefore does not faithfully test only the production score components.

The retained non-occluded set has 68 worker records, with 63 helmet-positive and 63 vest-positive records: only five negatives for each item. A reported 100% precision on this small, detector-initialized set is weak evidence of general performance.

Required correction: use one common production assignment implementation; vary only the intended score factors; keep worker eligibility, negative-head policy, and a justified common or development-set-calibrated threshold policy fixed; use one-to-one worker matching; report TP/FP/FN and sample support. Distinguish single-factor tests (C, Z, A) from leave-one-out tests (ZA, CA, CZ). Include both if the paper claims both. Do not replace historical numbers with guesses.

### 2. Tracking changes need narrower interpretation

The comparison admits lower detector scores, but it also changes the available equipment detections and downstream status decisions. Changes in events cannot be attributed solely to the second association stage without instrumentation or a separate controlled comparison. More unique IDs can mean recovered workers or identity fragmentation; neither interpretation is established by the count alone. The reported fragmentations count gaps within an ID and are not standard identity-labeled MOT fragmentation scores.

One input is named `gemini_generated_video_e024c872.mp4`. Its contribution is 119 frames, two tracks, two events, and three gaps at each threshold. Separating that row gives real-video-only aggregates of 1130 frames, 89/96 tracks, 53/55 events, and 117/98 gaps. These are arithmetic subtotals of the existing run, not a new evaluation. Confirm provenance before naming the generation tool as an established fact in the paper; a filename alone does not fully document provenance.

The older tracking totals in Section V.F use a different scope and must be clearly separated from Table V. Include a video manifest, durations, sampled frames per clip, reset policy, and the maximum 300 sampled frames per clip.

### 3. Detector results are transcribed correctly, with remaining evaluation limits

Original: precision 0.9173, recall 0.8656, mAP50 0.9223, mAP50-95 0.5953 on 171 images. Filtered: 0.9166, 0.8645, 0.9229, 0.5951 on 167 images. The hash procedure includes mirrored training images and excludes four test images with minimum distances 2, 0, 3, and 2.

The sentence that the filtered evaluation retained the same 'class ordering' is ambiguous. If it means AP50 rank order, it is false: filtered helmet AP50 is 0.9509278 and person AP50 is 0.9504048, reversing the original ranking. Say 'the same five classes' if class identity/order in the output file is intended.

Filtering the test split does not repair validation overlap or establish scene-disjoint selection. The paper reports six zero-distance validation matches; explain their implications for checkpoint selection. Add confidence intervals and a matched baseline if claiming superiority or robust generalization.

### 4. Implementation claims need correction

Source-timestamp intervals and the current frame copy before event callbacks are visible in `utils/video_pipeline.py`, supporting the timer and snapshot fixes. Section VI nevertheless says the application and evaluator 'should use' a common time base. Replace this stale instruction with the implemented behavior and separately describe any unresolved gap/expiry policy.

The retention statement is too broad. Upload cleanup was added to `ppe_monitor/app.py` at application startup. The separate root `app.py`, which also saves uploads, has no corresponding cleanup call. Snapshot cleanup occurs at video-session start. These are opportunistic cleanup triggers, not a guaranteed 30-day maximum age during a continuously running service. The YAML upload-retention setting is not itself proof that all application entry points enforce it. Either implement and test a complete retention policy or accurately describe the triggers and entry point.

The state machine preserves evidence through unknown/missing observations. Therefore 'sustained' evidence should not imply uninterrupted visibility. Describe the gap policy explicitly and validate expiry behavior.

### 5. References and mathematical presentation

Reference [19] is incorrect. Its DOI resolves to a different paper, 'Few-Shot Learning With Localization in Realistic Settings'. Correct IEEE metadata for the intended paper:

K. Duan, S. Bai, L. Xie, H. Qi, Q. Huang, and Q. Tian, 'CenterNet: Keypoint Triplets for Object Detection,' in Proc. IEEE/CVF International Conference on Computer Vision (ICCV), 2019, pp. 6568-6577, doi: 10.1109/ICCV.2019.00667.

Official record: https://ieeexplore.ieee.org/document/9010985/

The bibliography's full author names, if used in the editable source, should be Honggang Qi and Qingming Huang. Reference [23] (Deep SORT) is listed but not cited in this PDF. Cite it in a relevant discussion or remove it. References should be renumbered in order of first appearance: the current [10]-[22] group appears before several lower-numbered citations. Replace the list of 13 detector names with a short synthesis of the works directly relevant to the method; a reference-count target is not a reason to retain irrelevant entries.

DOI metadata was checked for the journal/conference references. Several papers have different CVF and IEEE page ranges. These are edition differences, not evidence that the papers are fictional. If consistently using IEEE DOI pagination, use: [14] 2999-3007; [15] 2980-2988; [18] 9626-9635; [20] 10778-10787; [21] 5562-5570. Alternatively cite the corresponding CVF edition consistently. Online software documentation and dataset links need version/access details. Crossref does not index every DataCite DOI; a Crossref 404 is not proof of an invalid dataset or arXiv DOI.

The CHVG base paper supports the published 1699 images and eight classes: https://peerj.com/articles/cs-999.pdf . Its counts must remain distinct from the local converted five-class dataset.

Equation (4) needs an explicit binary domain X_gw in {0,1}; the row/column inequalities alone do not completely define a binary assignment. Equations (1)-(3), the intervals, and the thresholds agree with the inspected production score.

## Writing and layout

The two-column PDF is readable. No obvious clipped figures, table collisions, or missing glyphs were visible in the rendered pages. Page 8 is mostly references in one column; final column balancing and spacing should follow the chosen journal template. Some PDF text extraction maps ligatures and mathematical symbols to private-use characters even though they render correctly; validate searchable/copyable text during final export.

The prose is grammatical but repetitive. Sections I.A and III.G repeat the evidence/status/event distinction; Sections III.F and III.G repeat transitions; Sections V.G and VI repeat evaluation limits. Consolidating these would improve clarity without altering results. Remove the section-by-section roadmap if the venue does not require it. Replace repeated 'retained', 'supplied', 'inspected', and 'available evidence' wording with a precise description of the experiment and its artifact identifier. Keep each limitation where it best qualifies the claim; do not erase it to sound more confident.

Example method wording: 'Each tracked worker has a separate state for each required item. Missing equipment starts the onset timer. An event opens after the accumulated absence reaches 2.0 s and clears after 1.5 s of compliant updates. Unknown observations leave the current state and timers unchanged.' Add the documented later-update behavior for zero-second settings when explaining the sweep.

Example result wording: 'At a clearance interval of 1.5 s, increasing onset from 0 to 2.0 s reduced recorded events from 102 to 13 (87.3%). This measures the effect of the event rule; it does not measure false-alarm reduction.'

Example figure caption: 'Spatial assignment geometry. Left: illustrative worker and equipment boxes with 0.10H upward padding. Right: vertical intervals within which the body-position factor equals one; weights decrease linearly outside each interval.'

The Turnitin similarity highlights visibly include references, affiliations, and standard terminology as well as prose. Preserve correct titles, author details, technical terms, and citations. Review overlapping explanatory passages against their actual sources and rewrite from the authors' understanding where needed. Do not disguise text, remove legitimate attribution, or claim a zero AI/similarity score. Retain an accurate AI disclosure; name any confirmed synthetic-data tools and their roles separately from editorial assistance.

## Submission decision

This is a structured research draft, not a publication-ready validation of worker safety monitoring. Priority order: repair the controlled comparison; correct references and implementation claims; document video/data provenance and timing; add independent labels or narrow the contribution to a descriptive system study; streamline the prose; then apply the selected venue's format and run a fresh similarity review on that exact PDF. Journal acceptance and the next Turnitin scores cannot be guaranteed.

Evidence paths: `output/pdf/ppe_ieee_journal/rechecked_test_metrics.csv`, `output/pdf/ppe_ieee_journal/evidence/dedup_eval/summary.json`, `output/pdf/ppe_ieee_journal/evidence/video_conf_compare/summary.csv`, `results/debounce_ablation.csv`, `results/latency_breakdown.csv`, `data/gt_association.json`, `tmp/eval_prior_ablation.py`, `tmp/eval_video_conf_compare.py`, `scripts/benchmark_latency.py`, `utils/hungarian_assoc.py`, `utils/compliance_tracker.py`, `utils/video_pipeline.py`, `app.py`, and `ppe_monitor/app.py`. Paths are relative to the repository root. External reference metadata snapshots are saved in `tmp/pdfs/review/reference_metadata.json`.
