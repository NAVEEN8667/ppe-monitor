# Worker-Level Protective Equipment Monitoring with Spatial Assignment and Temporal Hysteresis

Kravanth M B, Mohammed Harris M D, Praneetha R S, and Dharshini

Department of Computer Science and Design, Kongu Engineering College, Perundurai, India

Kravanth M B: kravanthmb.23csd@kongu.edu; Mohammed Harris M D: mohammedharrismd.23csd@kongu.edu; Praneetha R S: praneethars.23csd@kongu.edu; Dharshini, M.E., Assistant Professor: dharshini.csd@kongu.edu

**Abstract—** Worker-level monitoring of personal protective equipment requires a decision about which detected item belongs to each worker and when an observed absence should become an alert. This paper describes a video analysis pipeline that combines the small variant of the You Only Look Once version 11 detector, ByteTrack tracking, geometric item assignment, and temporal hysteresis. The assignment score combines item containment, a vertical body-position prior, and horizontal alignment. Separate onset and clearance timers convert item states into recorded events. A fresh evaluation of the supplied detector checkpoint on a local test partition of 171 images reproduced a mean average precision of 0.9223 at an intersection-over-union threshold of 0.50 and 0.5953 across thresholds from 0.50 to 0.95. The saved temporal sweep recorded 102 events with a zero-second onset setting and 13 events with a two-second onset setting at the same clearance setting. This reduction describes event suppression; independent annotation is required to establish its effect on alert accuracy. The implementation audit also identified differences between application and evaluation timing and between simulated processing benchmarks and complete video operation. The resulting evidence supports detector performance on the existing image partition and documents the behavior and evaluation requirements of the integrated monitoring pipeline.

**Index Terms—** Personal protective equipment, object detection, worker tracking, spatial assignment, temporal hysteresis, construction monitoring.

## I. Introduction

Personal protective equipment (PPE) monitoring involves more than locating a helmet or vest in an image. A worker-specific decision requires the equipment to be associated with a person and interpreted under an explicit compliance rule. Earlier research examined both hardhat localization and the joint interpretation of workers and protective clothing [1], [2]. Such interpretation becomes particularly relevant when several workers occupy nearby image regions.

Video introduces a further decision: the time at which an intermittent observation should be recorded as an event. A missing detection can reflect an uncovered body region, limited visibility, or detector uncertainty. Spatial assignment and temporal filtering therefore affect the meaning of a recorded alert, even when the object detector remains unchanged.

This paper describes an implemented combination of detection, worker tracking, geometric assignment, and separate onset and clearance timers. Its contributions are an explicit mathematical description of the implemented assignment rule, a reproducible detector evaluation using the supplied checkpoint and image partition, and an analysis that separates descriptive event suppression from independently established alert accuracy. The work concerns system integration; a new detector architecture is not introduced. Comparisons are restricted to the evidence available from the supplied implementation and retained evaluation artifacts.

Section II reviews detection, geometric reasoning, and tracking. Section III defines the implemented method. Section IV describes the data and evaluation procedures, followed by results in Section V. Section VI sets out evaluation boundaries and further work, and Section VII concludes the paper.

## II. Related Work

### A. Detection and Worker-Level Interpretation

Wu et al. developed a hardhat detector using a single-shot architecture and reverse progressive attention [1]. Nath et al. investigated multiple approaches to worker-level PPE verification and extended Pictor annotations to workers, hats, and vests [2]. These studies establish that the relation between a worker and nearby equipment is already part of PPE research; equipment localization alone is not an adequate description of the literature.

Ferdous and Ahsan introduced the colored-hardhat, vest, and glass (CHVG) dataset and evaluated variants of the You Only Look Once X (YOLOX) detector [3]. Their published dataset contains 1,699 images and eight annotation classes. The local converted copy examined here contains 1,698 images and uses five training classes—helmet, vest, no-helmet, goggles, and person—so its exact release and exclusion history require confirmation. Published scores from that work are not directly comparable with the present evaluation because class consolidation, partition membership, and evaluation settings differ.

### B. Geometric Reasoning

Chen and Demachi combined object and individual detection with geometric relationships and a hierarchical scene graph to interpret PPE usage [4]. Accordingly, spatial reasoning is treated here as an established direction. The implemented alternative uses a simple score and per-class linear assignment. The relevant empirical question is whether these particular priors improve worker-level decisions under a fixed detector and labeled evaluation protocol. The available comparison provides only a limited answer to that question.

### C. Tracking and Event Interpretation

Simple Online and Realtime Tracking (SORT) combines motion prediction and assignment for online tracking [5]. ByteTrack additionally uses lower-scoring detections in a second association stage [6]. That mechanism depends on the detections supplied to the tracker; an upstream confidence filter can remove the candidates needed by the second stage.

Track identifiers provide a reference for temporal event state, but tracking continuity and alert correctness are distinct properties. A longer onset threshold can reduce the number of recorded events while also suppressing short genuine violations. The scope of this study is therefore the implemented combination of spatial assignment and temporal decision rules, with detector accuracy, status agreement, and event counts interpreted separately.

## III. Methodology

### A. Processing Architecture

The video path consisted of frame selection, detection and tracking, item assignment, and per-track event updates. Fig. 1 summarizes these stages. Local video files, webcam indices, and Real Time Streaming Protocol (RTSP) sources were supported by the input wrapper. Files supplied video timestamps; webcam and RTSP sources used elapsed monotonic time.

Frame selection and resize → YOLO11s and ByteTrack → Spatial assignment and item states → Onset/clearance timers and event storage

Fig. 1. Implemented video processing stages. Worker identities connect spatial item states to temporal event records.

The configured source selection rate was 15 frames per second (FPS). Frames larger than the configured limit were resized so that the longer dimension became 640 pixels, preserving aspect ratio. The detector then applied its own input preprocessing. Source selection did not guarantee the requested sampling rate for every native frame rate.

The detector was the small variant of Ultralytics YOLO11, denoted YOLO11s [7]. Its output labels were helmet, vest, no-helmet, goggles, and person. The video call used confidence 0.30, non-maximum suppression intersection-over-union (IoU) threshold 0.45, and the ByteTrack configuration. Only person identifiers were used to index downstream worker states. Detections without a valid track identifier were excluded from temporal updates.

The inspected tracker configuration used a high-score threshold of 0.25 and a low-score threshold of 0.10. The upstream 0.30 confidence threshold therefore excluded the lower-score candidates normally used by ByteTrack's second association stage. This setting limits the extent to which results can be attributed to that particular ByteTrack mechanism.

### B. Composite Spatial Score

Let $b_w=(x_1,y_1,x_2,y_2)$ denote a worker box with height $H_w=y_2-y_1$, and let $b_g$ denote an item box. The worker box was extended upward by $0.10H_w$, producing $\widetilde b_w$. The item containment term was

$$
C(g,w)=\frac{|b_g\cap\widetilde b_w|}{\max(|b_g|,10^{-6})}. \tag{1}
$$

Here, $|b|$ denotes box area. The normalized vertical item-center coordinate was $r=(y_g^{\mathrm{center}}-y_1)/\max(H_w,10^{-6})$. For the class interval $[l_c,u_c]$, the body-position multiplier was

$$
Z_c(r)=\max\{0,1-4d(r,[l_c,u_c])\}, \tag{2}
$$

where $d$ is zero inside the interval and the distance to its nearest endpoint outside it. The intervals in Eq. (2) were $[0,0.25]$ for helmet, $[0,0.30]$ for goggles, $[0.20,0.75]$ for vest, and $[0,0.20]$ for no-helmet. These are soft priors rather than hard anatomical boundaries.

The horizontal multiplier $A(g,w)$ was one when the item center lay within the worker's horizontal extent and 0.5 otherwise. The implemented score was

$$
S(g,w)=C(g,w)Z_c(r)A(g,w). \tag{3}
$$

Detection confidence was used upstream but was not multiplied into this score.

### C. Assignment and Item States

Positive items were assigned separately for each class. With $G_c$ candidate items and $W$ workers, the score matrix had $G_c$ rows and $W+G_c$ columns for the required classes: one slot per worker and one zero-score dummy slot per item. The real assignment objective was

$$
\begin{aligned}
\max_X\;&\sum_g\sum_w S(g,w)X_{gw},\\
\text{subject to }&\sum_w X_{gw}\leq1,\quad
\sum_g X_{gw}\leq1.
\end{aligned} \tag{4}
$$

The code minimized the negated score matrix using SciPy's linear assignment solver. SciPy documents a modified Jonker–Volgenant implementation [8]. Assigned pairs with scores below 0.25 were discarded after optimization. Workers shorter than 40 pixels in the caller-image coordinate system were marked unknown; their assignments were also discarded after optimization.

No-helmet detections followed a separate greedy best-score rule with the same acceptance threshold. They set helmet status to absent only when no positive helmet had already been assigned. For sufficiently tall workers, any remaining unassigned required item was treated as absent. Helmet, vest, and goggles were required by the inspected configuration. Thus, the default decision rule used missing positive evidence as an absence indication. It did not require a negative class for every item, and it did not implement a frame-edge visibility test.

### D. Temporal Decision Rule and Algorithm

Each worker identifier and required item had a state in the set compliant, onset, violating, or clearing. On the first absent-item observation, the onset accumulator was initialized to the supplied elapsed interval. Subsequent absent-item updates accumulated time and opened an event when the onset threshold was reached. A present-item observation during onset reset that pending decision. An open event entered clearing after a present-item observation and closed after subsequent compliant updates reached the clearance threshold. Renewed absence during clearing restored the violating state. Unknown observations left state and timers unchanged.

The configured onset and clearance settings were 2.0 s and 1.5 s. Threshold comparisons occurred on updates after entry to the corresponding pending state. Consequently, a zero-second onset setting still required a later violating update. Unknown or missing observations did not reset accumulated onset evidence.

Algorithm 1: Frame-to-event processing.
For each selected frame, detections and available identities were obtained. Person boxes and item boxes were separated. Equations (1)–(3) formed class-specific scores, and Eq. (4) determined positive-item assignments. Low-score and small-worker assignments were discarded, negative head evidence was resolved, and remaining required items received present, absent, or unknown states. Valid worker identities then indexed the temporal state machine, whose callbacks recorded opening and closing events.

The application supplied processing-time intervals to these timers while retaining video timestamps for file events. The temporal evaluator instead supplied video-time intervals. This distinction is material: an offline processing rate can alter application event timing even when the underlying file is unchanged.

## IV. Experimental Setup

### A. Dataset and Partition Checks

The local CHVG conversion merged blue, red, white, and yellow hardhats into helmet; mapped head to no-helmet and glass to goggles; and retained vest and person. The source dataset record is the CHVG Dataset on Figshare [9]. The conversion code clamped boxes to image boundaries, excluded invalid boxes, and normalized center coordinates and dimensions. Its split routine shuffled image pairs with a default seed of 42. A retained manifest proving the exact invocation was not available.

Table I gives counts obtained directly from the current label files and covers the five classes used by the trained detector. Every counted image had a corresponding label file. The 171 test images contained 1,072 annotated objects.

TABLE I. Recounted Local Images and Annotated Instances

| Quantity | Training | Validation | Test |
| — | — | — | — |
| Images | 1358 | 169 | 171 |
| Helmet | 2833 | 372 | 326 |
| Vest | 1719 | 226 | 192 |
| No-helmet | 601 | 69 | 60 |
| Goggles | 412 | 56 | 64 |
| Person | 3775 | 469 | 430 |

Byte-level Message Digest 5 (MD5) checks found no identical files shared between training and either validation or test. A separate 64-bit difference-hash screen compared grayscale images resized to nine by eight pixels with LANCZOS resampling, including horizontally mirrored training images. Four test images had a minimum Hamming distance no greater than three; six validation images had distance zero. These are similarity candidates, not a complete scene-independence test. [DATA NEEDED: dataset release, local exclusion manifest, and scene-disjoint partition provenance].

### B. Training and Checkpoint Provenance

The supplied checkpoint recorded initialization from yolo11s.pt, a configured maximum of 100 epochs, patience 20, batch size 16, image size 640, seed zero, and automatic optimizer selection. Its retained history contained 83 epochs. Stored augmentation settings included horizontal-flip probability 0.5, mosaic probability 1.0, translation 0.1, and scale 0.5. These were recorded settings rather than newly inferred training choices. The training environment is reported as an Amazon Web Services Elastic Compute Cloud (AWS EC2) g4dn.xlarge instance with an NVIDIA T4 GPU, four virtual central processing unit cores, and 16 GiB memory; the repository's AWS setup scripts are consistent with that report, but an instance execution log is not retained.

The checkpoint recorded Ultralytics 8.4.120. The adjacent local training log contained a different, shorter run and was not used as the history of this checkpoint. The exported epoch field had been stripped, and a historical weighted-metric calculation did not agree with selection by mean average precision across IoU thresholds. [DATA NEEDED: original training log, selected checkpoint epoch, and resolved optimizer and learning-rate schedule].

### C. Detector Evaluation

A fresh central processing unit (CPU) evaluation used Python 3.14.7, PyTorch 2.14.1+cpu, and Ultralytics 8.4.171. The supplied weights were evaluated on the existing test partition at image size 640, batch size eight, confidence floor 0.001, and non-maximum suppression IoU 0.70. These evaluation thresholds were distinct from the video operating thresholds. The checkpoint checksum and unrounded results were retained with the revision materials.

Precision and recall were reported from the evaluator's precision–recall operating-point selection, rather than asserted at video confidence 0.30. Average precision (AP) summarized the precision–recall curve for each class. AP50 used a matching IoU of 0.50; AP50–95 averaged across matching thresholds from 0.50 to 0.95 in steps of 0.05. Mean average precision (mAP) then averaged AP across the evaluated classes.

### D. Spatial and Temporal Comparisons

The retained association annotation file contained 15 frames from three videos and 70 worker records, of which 68 were not marked occluded. The evaluator compared nearest-center assignment, containment-only assignment, and the composite-score method. It scored helmet and vest presence after matching each reference worker to a predicted person at IoU at least 0.50. This measured worker-item status agreement, not correspondence between individually labeled equipment boxes and workers. The labeler initialized worker boxes from detector output; [DATA NEEDED: independent annotation protocol, reviewer identities, and complete worker/item ownership labels].

The saved temporal sweep varied onset over 0.0, 1.0, 2.0, and 3.0 s and clearance over 0.5, 1.5, and 2.5 s. A script generated reference intervals from detector states with hysteresis, so accuracy relative to those intervals was not treated as independent event validation. [DATA NEEDED: human-labeled event intervals, stable identity mapping, video-specific matching, and one-to-one event evaluation].

### E. Archived Processing Benchmark

The retained benchmark timed a random 640-by-640 image and fixed downstream geometry for two workers and two items. It measured resizing, a detector/tracker call, assignment, timer updates, and annotation with image encoding. The CPU path specified ten warmup calls and thirty timed iterations; the graphics processing unit (GPU) path specified twenty and one hundred, respectively. Capture, network transfer, database writes, and notification delivery were outside the timed stages. [DATA NEEDED: original benchmark hardware and software log, synchronized repeated timings, and full video-pipeline measurements].

## V. Results and Discussion

### A. Reproduced Detector Results

Table II reports the fresh evaluation. All per-class values reproduced the saved test-metric file to four decimal places. The aggregate precision was 0.9173 and recall was 0.8656. The lower mAP50–95 value relative to mAP50 indicates sensitivity to stricter localization overlap, rather than an equivalent decline in category recognition alone.

TABLE II. Reproduced Detection Results on 171 Test Images

| Class | Precision | Recall | AP50 | AP50–95 |
| — | — | — | — | — |
| Helmet | .9398 | .9095 | .9461 | .6020 |
| Vest | .8869 | .8581 | .9236 | .6410 |
| No-helmet | .9149 | .8167 | .8788 | .5671 |
| Goggles | .9298 | .8275 | .9123 | .5322 |
| Person | .9149 | .9163 | .9510 | .6344 |
| Mean | .9173 | .8656 | .9223 | .5953 |

Goggles had the lowest AP50–95, whereas no-helmet had the lowest AP50. Differences in support, visual scale, and annotation characteristics are plausible influences, but the retained evidence does not isolate their individual effects. The test partition contained fewer goggles and no-helmet instances than person or helmet instances. Results describe this partition; uncertainty estimates and independent scene testing remain to be established.

### B. Worker-Item Status Comparison

Table III transcribes the saved comparison for the 68 evaluated worker records. Containment-only and composite-score assignment had the same reported precision, recall, and F1 score. The evidence therefore does not establish an additional status-agreement benefit from the body-position and horizontal priors on these annotations.

TABLE III. Archived Helmet/Vest Status Comparison (Percent)

| Method | Precision | Recall | F1 |
| — | — | — | — |
| Nearest center | 100.00 | 76.98 | 87.00 |
| Containment only | 100.00 | 81.75 | 89.96 |
| Composite score | 100.00 | 81.75 | 89.96 |

The annotations and evaluation procedure constrain the interpretation of these scores. Workers omitted by the detector during annotation were not independently enumerated, and worker matching did not enforce a global one-to-one constraint. The script's cross-worker count was incremented for an incorrect positive item state, which does not by itself identify the true owner of an item. The recorded precision is consequently not a verified ownership-assignment precision. A separate historical table of 447 detected worker instances describes decision distributions and was not combined with this labeled comparison.

### C. Event Suppression

At a fixed clearance setting of 1.5 s, increasing the onset setting reduced the saved event count from 102 to 13 at 2.0 s, a reduction of 87.3%. Table IV shows the matched-clearance comparison. The percentage was calculated as $100(102-13)/102$.

TABLE IV. Archived Event Counts at a Fixed 1.5-s Clearance

| Onset (s) | Opened events | Reduction (%) |
| — | — | — |
| 0.0 | 102 | 0.0 |
| 1.0 | 27 | 73.5 |
| 2.0 | 13 | 87.3 |
| 3.0 | 7 | 93.1 |

This pattern is consistent with requiring more accumulated absent-item evidence before opening an event. It does not establish which suppressed events were erroneous. The saved sweep's reference-based recall also declined as onset increased, but its detector-derived reference intervals preclude interpreting that value as independent sensitivity to real violations. Physical-onset latency and deployment alert precision require separately annotated events. The 2.0-s setting is therefore a configured operating choice, not an experimentally established optimum.

### D. Tracking and Processing Scope

The saved tracking summary reported 91 track identifiers across the six real-video rows, with 116 temporal-gap fragmentations and seven estimated identity switches. A seventh, synthetic sequence was excluded from those sums. These counts summarize tracker output. They are not identity-labeled tracking accuracy and do not establish causation by crowding, illumination, or weather. [DATA NEEDED: video source and license manifest, tracker reset policy, and a reproducible identity-labeled tracking run].

Table V reports archived stage means in milliseconds. The GPU row identifies execution through Compute Unified Device Architecture (CUDA), not independently authenticated hardware. Its 15.69-ms stage sum corresponds to the saved throughput estimate of 63.7 FPS; the CPU sum was 129.10 ms and 7.7 FPS. These are synthetic processing measurements rather than full video service throughput. They do not establish the delivered rate of the application configured to select frames at 15 FPS.

TABLE V. Archived Synthetic Stage Means in Milliseconds

| Stage | CPU | CUDA |
| — | — | — |
| Resize | .50 | .48 |
| Detection and tracking | 125.31 | 12.53 |
| Spatial assignment | .20 | .07 |
| Temporal update | .01 | .01 |
| Drawing and encoding | 3.09 | 2.60 |
| Sum | 129.10 | 15.69 |

## VI. Limitations and Future Work

### A. Data and Evaluation Boundaries

The detector was evaluated on a single existing image partition with perceptually similar images across splits. Scene-disjoint evaluation, multiple training seeds, and uncertainty estimates would clarify the extent of generalization. Matched detector baselines are also required before comparative architectural claims can be made. [DATA NEEDED: matched baseline runs, repeated trials, and uncertainty estimates].

Worker-level annotation should include all visible workers, explicit equipment ownership, and visibility labels independent of detector output. Human-reviewed event intervals should be established before selecting temporal thresholds. The temporal matcher should use video-specific identities and exclusive event pairs so that one event does not explain several reference intervals without an explicit policy.

### B. Implementation and Deployment

Application and evaluator timers should use the same documented time base for file processing. Track expiry and unknown-state behavior also require explicit treatment so that evidence separated by long gaps is not interpreted as continuous observation. Eligibility filtering before assignment deserves evaluation because the current post-assignment rejection can leave admissible alternatives unused.

The minimum-height rule approximates visibility but does not identify boundary clipping or partial occlusion. Separate evaluations for distant workers, overlapping people, low illumination, and adverse weather would support better visibility rules. A measured video benchmark should include capture, decoding, storage, and communication, with repeated synchronized timings on documented hardware.

The application stored full annotated image snapshots and retained uploaded images. Snapshot callbacks could access the previously displayed frame rather than an event-specific crop. Retention limits, access control, event-frame alignment, and privacy-preserving cropping are therefore implementation priorities. Track identifiers represented trajectories and were not biometric identities.

## VII. Conclusion

The implemented pipeline combined YOLO11s detections, ByteTrack identities, a composite geometric assignment score, and temporal event hysteresis. Fresh testing reproduced mAP50 of 0.9223 and mAP50–95 of 0.5953 on the supplied 171-image partition. Archived temporal results showed fewer opened events at longer onset settings, while the retained status comparison did not distinguish the composite assignment from containment-only matching. The evidence supports a reproducible detector result and an inspectable monitoring design. Independent worker and event annotations, aligned time bases, and complete video measurements are the next requirements for establishing deployment performance.

## Disclosure

Editorial assistance included language-model support for manuscript revision. [DATA NEEDED: confirm human review and venue-specific assistance disclosure].

## References

[1] J. Wu, N. Cai, W. Chen, H. Wang, and G. Wang, “Automatic detection of hardhats worn by construction personnel: A deep learning approach and benchmark dataset,” Automation in Construction, vol. 106, Art. no. 102894, 2019, doi: 10.1016/j.autcon.2019.102894.

[2] N. D. Nath, A. H. Behzadan, and S. G. Paal, “Deep learning for site safety: Real-time detection of personal protective equipment,” Automation in Construction, vol. 112, Art. no. 103085, 2020, doi: 10.1016/j.autcon.2020.103085.

[3] M. Ferdous and S. M. M. Ahsan, “PPE detector: a YOLO-based architecture to detect personal protective equipment (PPE) for construction sites,” PeerJ Computer Science, vol. 8, Art. no. e999, 2022, doi: 10.7717/peerj-cs.999.

[4] S. Chen and K. Demachi, “Towards on-site hazards identification of improper use of personal protective equipment using deep learning-based geometric relationships and hierarchical scene graph,” Automation in Construction, vol. 125, Art. no. 103619, 2021, doi: 10.1016/j.autcon.2021.103619.

[5] A. Bewley, Z. Ge, L. Ott, F. Ramos, and B. Upcroft, “Simple online and realtime tracking,” in Proc. IEEE Int. Conf. Image Processing, 2016, pp. 3464–3468, doi: 10.1109/ICIP.2016.7533003.

[6] Y. Zhang et al., “ByteTrack: Multi-object tracking by associating every detection box,” arXiv:2110.06864, 2022, doi: 10.48550/arXiv.2110.06864.

[7] G. Jocher and J. Qiu, “Ultralytics YOLO11,” software, 2024. [Online]. Available: https://docs.ultralytics.com/models/yolo11/. Accessed: Oct. 10, 2026.

[8] SciPy Developers, “linear_sum_assignment,” SciPy Documentation. [Online]. Available: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html. Accessed: Oct. 10, 2026.

[9] M. Ferdous and S. M. M. Ahsan, “CHVG Dataset,” Figshare, dataset, 2022, doi: 10.6084/m9.figshare.19625166.v1.
