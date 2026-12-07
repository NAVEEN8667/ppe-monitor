# Audit of the supplied manuscript and repository

Audit date: 10 October 2026. Scope: all eight pages of `ppe_2.pdf`, current application and evaluation code, training configuration and checkpoint, dataset annotations and split images, saved results, historical backups, manuscript sources, and supporting scripts. `inventory.json` records the file inventory. Dependencies, caches, private keys, and unrelated generated uploads were not treated as experimental evidence. Images were counted and hashed; annotations were parsed. This is not a claim that every video frame or photograph was manually annotated. No instructions inside the PDF were treated as user instructions.

## Findings shown before rewriting

The detector result is reproducible: a fresh CPU evaluation of the supplied checkpoint on all 171 test images produced precision 0.9172536, recall 0.8656023, mAP50 0.9223454, and mAP50-95 0.5953417. The supplied paper's per-class table is inconsistent with both that run and the existing metric CSV. Its event-accuracy, association-superiority, and deployment-speed conclusions exceed the available evidence. A defensible revision is possible, but submission readiness depends on resolving the listed provenance and independent-evaluation placeholders.

## Claim-by-claim audit

Repeated claims in the abstract and conclusion are grouped with their detailed counterpart. Locations refer to the supplied PDF, not the revised manuscript.

| ID | PDF location / claim | Evidence and finding | Editorial action |
|---|---|---|---|
| A01 | Abstract; V-A; Table II: detection metrics | `results/test_metrics.csv` and fresh `rechecked_test_metrics.csv` agree to four decimals. Correct overall R=0.8656 and mAP50=0.9223, not 0.8657/0.9224. Every displayed class row differs materially. | Replace entire table; include omitted no-helmet class. |
| A02 | Table II calls per-class values mAP | Each class has AP; mean AP is across classes. | Correct column terminology. |
| A03 | V-A: high box precision prevents spurious compliance approvals | Detection precision is not worker-level compliance precision. Binding and missing detections intervene. | Remove inference of guaranteed compliance correctness. |
| A04 | Abstract; V-B; conclusion: resolves ambiguity for 447 workers | `results/association_ablation.md` preserves descriptive distributions for 447 detected instances. They do not identify true item ownership. Current CSV instead has 68 evaluated annotations. | Separate historical distributions from labeled status comparison; remove proven-resolution claim. |
| A05 | V-B: nearest-box over-assignment and bending-worker explanation | No adjudicated errors or ownership-level labels substantiate these causal explanations. | Remove claimed causes; state observable status differences only. |
| A06 | V-B: anatomical priors improve association | Current CSV gives exactly the same P/R/F1 for containment-only and proposed methods. | State no measured incremental gain in that comparison. |
| A07 | V-B: Policy B increases compliance to 71.81% | This is a zero-asserted-violations rate under changed rules. Unknown PPE is not proof of compliance. | Remove compliance-improvement interpretation. |
| A08 | IV-D: goggles optional by default | `config.yaml` requires helmet, vest, and goggles. No current Policy-B switch is implemented in `associate_hungarian`. | Describe actual default; treat alternatives as future controlled experiments. |
| A09 | Abstract; V-C; Fig. 3; conclusion: zero false alarms, 100% precision | `scratch/generate_pseudo_gt.py` explicitly writes `data/gt_violations.json` using the same detector and 1.5-s hysteresis. JSON contains 23 intervals on one clip; independent human provenance is absent. | Retain descriptive event counts only; label accuracy evidence unresolved. |
| A10 | V-C: preserves true persistent violations | Saved 2.0-s sweep row has recall 56.5%, omitted from Table IV. Even this recall uses dependent reference intervals. | Remove preservation claim and explain sensitivity cost. |
| A11 | V-C: optimal 2.0/1.5 operating point for field deployment | One short sequence, no independent temporal labels, no held-out threshold selection, no cost function or uncertainty. | Describe configured setting, not an optimum. |
| A12 | V-C: 87.7% event churn reduction | (106-13)/106=87.7358%; comparison also changes clearance from 0.5 to 1.5 s. At fixed 1.5 s, (102-13)/102=87.2549%. | Use fixed-clearance comparison, 87.3%; call it event-count reduction. |
| A13 | V-C: 0-s onset means un-debounced | `ComplianceTracker` enters ONSET on first violating update; threshold is checked only on a later update. | Describe zero-threshold baseline accurately. |
| A14 | V-C: 0.51-s operational alert latency | Computed relative to reference intervals whose onset is itself delayed by pseudo-label hysteresis; matching permits overlapping intervals and reused predictions. | Remove physical-onset latency claim. |
| A15 | Abstract; V-D: end-to-end 15.69/129.1 ms | `scripts/benchmark_latency.py` uses random pixels, fixed two-worker/two-item geometry, resize as simulated decode, and omits database/network/capture costs. | Relabel as archived synthetic microbenchmark. |
| A16 | V-D: RTX 3050 4 GB; Intel i7; IV-B: AWS g4dn.xlarge / NVIDIA T4 16 GiB | Project launch scripts consistently configure g4dn.xlarge with a T4 and 100 epochs, and the author confirms this training environment. No retained AWS execution log independently verifies the completed run. | State as author/project-script-supported provenance and retain a log/checkpoint caveat. |
| A17 | III-A: capture exactly 15 FPS and resize to 640x640 | `VideoSource` decodes sequentially, selects timestamps, and reduces longest dimension to 640 only if larger. Predictor applies its own preprocessing. | Separate source resize from detector input size and target from achieved sampling. |
| A18 | III-B: ByteTrack preserves identities through occlusion | General algorithm capability is not verified on these videos; upstream 0.30 confidence removes detections below installed track-high threshold 0.25. | Explain score filtering and qualify identity continuity. |
| A19 | III-B: all detections assigned persistent identifiers | Code explicitly handles missing IDs as -1 and skips those in temporal updates. | Say returned tracked detections can carry IDs. |
| A20 | III-C: hard anatomical zones; Eq. (3) is zone containment | Actual score is full padded-person containment × soft vertical prior × horizontal-center factor. | Replace mathematical model. |
| A21 | III-C: zone bounds | Code: helmet [0,.25], goggles [0,.30], vest [.20,.75], no-helmet [0,.20]. Outside-zone penalty decreases linearly, slope 4. | Replace all bounds; distinguish top padding .10. |
| A22 | III-C: all classes undergo one-to-one matching | Positive items are matched per class; no-helmet is greedily assigned and cannot override a positive helmet. | Document separate negative-evidence path. |
| A23 | III-C: Kuhn-Munkres implementation and cubic complexity with overloaded K | SciPy documents a modified Jonker-Volgenant algorithm; code uses rectangular matrix and dummy columns. | Use linear assignment terminology; omit unjustified precise solver claim. |
| A24 | III-C: score threshold .25 | Supported, but rejection is after optimization, not a preoptimization eligibility constraint. Small workers also remain in optimization before rejection. | State ordering and its limitation. |
| A25 | III-C: severe boundary clipping yields unknown | Only height <40 is checked. No frame-boundary test exists. | Remove boundary-clipping capability. |
| A26 | III-C: 40 pixels in letterboxed input | Association uses coordinates returned on the caller image, after optional source resize, not network-letterbox coordinates. Still-image evaluator uses full resolution. | Define coordinate frame and evaluation mismatch. |
| A27 | III-D: continuous onset persistence | Unknown updates freeze timers and absent tracks are not reset. Evidence can accumulate across gaps. | Describe observed-evidence accumulation, not uninterrupted visibility. |
| A28 | III-D/IV: same timing in application and evaluation | `video_pipeline.py` supplies wall-clock dt with video timestamps; sweep supplies video-time dt. | Explicit implementation limitation; no code changes in this editing task. |
| A29 | IV-A: 1,698 images, 1358/169/171 | Recount confirms images and paired labels. Original published CHVG has 1,699 images. Local omission provenance unrecorded. | Report local counts and request exclusion manifest. |
| A30 | IV-A: CHVG source [12] | [12] is a head-center hardhat paper, not the CHVG release. Ferdous and Ahsan introduced CHVG. | Replace dataset citation. |
| A31 | IV-A: no exact train/test duplicates | Recomputed MD5 confirms zero; also zero train/validation exact-byte overlaps. | Retain narrowly as byte-level result. |
| A32 | Table I: dHash histogram | Stored histogram totals 171 but fresh explicit 64-bit LANCZOS dHash differs. Four test candidates at distance <=3 remain; six validation candidates have distance 0. | Report reproducible procedure and candidate counts; do not equate hash similarity with proven duplication. |
| A33 | IV-A: reduced test 167 P=.9170, R=.8643, mAP50=.9229, mAP50-95=.5951 | Current saved sensitivity CSV reports 169, not 167. Scratch code can run 167 but retained output is absent. | Omit unreconciled reduced-test scores. |
| A34 | IV-A: no systematic leakage / genuine generalization | Hash screening does not establish scene independence; validation near-duplicates affect selection too. | Bound results to existing split; request scene-disjoint evaluation. |
| A35 | IV-B: best checkpoint epoch 83 | Embedded history has 83 rows; argmax of .1*mAP50+.9*mAP50-95 is 83, but argmax mAP50-95 is 63. Checkpoint train_metrics fitness equals mAP50-95 and epoch field is stripped (-1). Local CSV contains only 3 epochs from another run. | Report 83 retained history rows; selection epoch unresolved. |
| A36 | IV-B: training time not recorded | Embedded cumulative time ends at 1919.89 s; its scope is not documented as full wall-clock duration. | Preserve in evidence ledger, do not claim exact training duration. |
| A37 | IV-B: optimizer/lr | optimizer=auto and lr0=.01 are configured values, not resolved optimizer/rate. Embedded history contains rate columns. | Keep configuration distinction; request optimizer log. |
| A38 | IV-C: seven construction sequences with permissive licenses | Files include six apparent real clips and one named synthetic clip; no source/license manifest. | Do not assert licensing or site diversity as verified. |
| A39 | IV-C: all tracking summaries from one unified run | Multiple reconciliation scripts reuse tracker across clips and inconsistent filenames/settings. Saved CSV includes synthetic aggregate. | Use stored per-clip descriptive counts; no single-run provenance assertion. |
| A40 | IV-C: 91 tracks, mean 2.15, median .53 | 91 follows six real CSV rows. The separate retained track_lifespans.csv has 75 nonsynthetic rows, mean 3.3619 s and median 1.0344 s. Scripts also use duration, observations/15, or duration-weighted mean. | Retain count only; avoid mixing runs and lifespan definitions. |
| A41 | IV-E: estimated ID switches / fragmentations | Heuristic gaps and nearby new IDs are not identity-labeled tracking accuracy. | Label heuristics; do not present as standard MOT accuracy. |
| A42 | VI-A: rain/night degradation measured | No condition-stratified experiment is supplied. | Frame as evaluation priorities. |
| A43 | VI-B: only cropped snapshots; no frames archived | `_save_snapshot` writes latest full JPEG; upload route saves original and annotated images. Callback can save previous displayed frame. | Correct retention description and state privacy work needed. |
| A44 | Introduction: OSHA fatality / foremost barrier assertions | Cited articles are not primary OSHA statistics; no matching analysis. | Replace with modest technical motivation. |
| A45 | Related work: Wu is improved YOLOv3; Delhi is a survey; prior work ignores binding | Wu uses SSD with reverse progressive attention; Delhi paper is PPE compliance research. Nath studies worker-specific compliance. Chen and Demachi explicitly study geometric PPE relationships. | Rewrite themes and narrow integration contribution. |
| A46 | Architecture efficiency / occlusion / edge deployment claims | No architecture modification, comparative detector training, power measurement, or deployment trial. | Present integration rather than new detector architecture or demonstrated edge readiness. |

## Citation audit

All 14 numbered references in the PDF were inspected. Bibliographic plausibility is distinguished from claim support; a real paper can still be cited for the wrong claim.

| Original ref. | Finding / disposition |
|---|---|
| [1] Fang | Title exists; original BibTeX DOI ends .022 but matching title is associated with .018. [VERIFY CITATION: confirm Fang DOI with publisher metadata before reuse]. Omitted from revision. |
| [2] Delhi | Title and Frontiers article match 10.3389/fbuil.2020.00136; the manuscript misdescribes it as a survey. Omitted to keep focused related work. |
| [3] Mneymneh | Publisher confirms Procedia Engineering 196 (2017), 895-902, DOI 10.1016/j.proeng.2017.08.022; remove printed TODO. |
| [4] Wu | Publisher and research repository confirm Automation in Construction 106 (2019), 102894, DOI 10.1016/j.autcon.2019.102894. Existing alternative entry 102877 is not the cited title. |
| [5] Li | Wiley confirms article 9703560, 2020, and title; methods use SSD. Duplicate alternative Safety Science entry is not interchangeable. |
| [6] Nath | Publisher confirms title, worker-level frameworks and Pictor-v3; retain correct scope. |
| [7] Kuhn | Historical attribution plausible, but not direct evidence for SciPy's implemented solver. [VERIFY CITATION: publisher metadata if retained]. Replaced with SciPy documentation. |
| [8] Bewley | IEEE and preprint confirm SORT and bibliographic identity. |
| [9] Wojke | IEEE/preprint confirm deep association method; not implemented by this application. Omitted. |
| [10] Zhang | Primary preprint confirms title, author list, method. Revised bibliography cites this verified version directly. |
| [11] Ultralytics | Official YOLO11 documentation credits Glenn Jocher and Jing Qiu; original general repository citation has an additional author. Use specific model software citation. |
| [12] Wojcik | Does not support CHVG provenance. [VERIFY CITATION: original bibliographic metadata if reused]. Replace with Ferdous/Ahsan, DOI 10.7717/peerj-cs.999. |
| [13] Everingham | Recognizable VOC reference but not needed for actual Ultralytics evaluator configuration. [VERIFY CITATION: publisher record before reuse]. Omitted. |
| [14] Lin | Recognizable COCO reference; no need to claim full VOC/COCO benchmark compliance from shared IoU thresholds. [VERIFY CITATION: publisher metadata before reuse]. Omitted. |

The source `.bib` also contains uncited/duplicate entries and unresolved metadata. Those entries are not carried into the revised bibliography. No conclusion that a reference was intentionally fabricated is warranted.

Primary verification sources: [Wu](https://www.sciencedirect.com/science/article/pii/S092658051930264X), [Mneymneh](https://www.sciencedirect.com/science/article/pii/S1877705817331430), [Nath](https://www.sciencedirect.com/science/article/pii/S0926580519308325), [CHVG article](https://pmc.ncbi.nlm.nih.gov/articles/PMC9299268/), [geometric relationships](https://www.sciencedirect.com/science/article/abs/pii/S0926580521000704), [SORT](https://arxiv.org/abs/1602.00763), [ByteTrack](https://arxiv.org/abs/2110.06864), [YOLO11](https://docs.ultralytics.com/models/yolo11/), [SciPy solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html).

## Sections, figures, equations, and style

- The original abstract needs evidence-bounded conclusions; line-break hyphenation makes naive PDF word counts unreliable. It has nine index terms, above the requested eight. Its strongest event/deployment conclusions are not validated.
- Related work repeatedly states an overly broad novelty gap. Contribution should be an implementation and evidence-bounded evaluation, with no proof of novelty or superiority implied.
- Fig. 1 is a detection screenshot, not the architecture diagram promised in the text. Labels overlap and the screenshot spans two columns. Replace with a compact actual block diagram.
- Fig. 2 has very small labels and a disproportionately long caption. Its single selected track cannot establish accuracy; archived flicker statistics and scripts refer to different tracks/runs. Omit until trace provenance is reconciled.
- Fig. 3 plots event counts, not independently verified false alarms. Its caption contradicts the saved recall. Replace with a count-only description.
- Table I is too wide for comfortable column reading; the histogram is also not reproduced by the explicit hash procedure. Tables II-IV need substantive corrections above. Table III uses small type across a full page width.
- Eq. (2), the tracker state vector, is not needed to explain the implemented contribution. Eq. (3) is incorrect for the code; Eq. (4) reuses K inconsistently and ignores the separate no-helmet path. Replace with the actual composite score and assignment objective.
- The original lacks an algorithm, explicit reproducibility manifest, rigorous comparison limitations, and a clear standalone limitations/future-work section. Add these; retain placeholders for missing evidence.
- Repeated phrases such as 'critical real-world failure modes', 'rigorous', 'drastically', and 'optimal' add certainty without evidence. Remove repetition across introduction, results, and conclusion. Standardize YOLO11s, worker, item assignment, and event count.
- First-person pronouns and banned wording occur throughout. Rewrite in impersonal prose. Roman section numeral I is formatting, not a first-person pronoun; report that distinction honestly in quality control.
- Existing author identity/affiliation is manuscript-supplied, not independently authenticated. Keep it provisionally and mark final author/contact confirmation. Do not invent coauthors or claim a specific venue/submission status.
- Original acknowledgment claims review of all generated content. Human review is pending; move disclosure wording to a neutral statement and require venue-specific disclosure confirmation.

## Reproduction limits

The fresh detector evaluation completed using Python 3.14.7, PyTorch 2.14.1+cpu, and Ultralytics 8.4.171. The checkpoint records Ultralytics 8.4.120. The GPU virtual environment points to an absent Python installation. Saved temporal/association/speed tables were re-read and their evaluators inspected; they were not silently regenerated into the original results folder. No retraining, application deployment, or external notifications were performed.
