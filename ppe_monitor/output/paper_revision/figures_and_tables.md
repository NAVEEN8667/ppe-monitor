# Figures and tables: exact sources and next additions

The revised paper contains one code-derived block diagram and five compact data tables. It uses no generated scene illustration or unverified success screenshot.

| Item | Exact source and columns | Display / interpretation |
|---|---|---|
| Included Fig. 1: architecture | `utils/video_pipeline.py`, `utils/video_source.py`, `utils/hungarian_assoc.py`, `utils/compliance_tracker.py` | Four stages and downward arrows, with caption below. This is a diagram of code structure, not performance evidence. |
| Included Table I: dataset | `evidence_verified.json`: `train`, `val`, `test`, `images`, `instances` | Class counts mapped 0=helmet, 1=vest, 2=no-helmet, 3=goggles, 4=person. |
| Included Table II: detector | `rechecked_test_metrics.csv`: all rows, Precision, Recall, AP50, AP50-95 | Four-decimal values; final row class mean. |
| Included Table III: status comparison | `../../results/association_ablation.csv`: method, precision, recall, F1 | Archived status agreement, explicitly limited by annotation design. |
| Included Table IV / suggested event plot | `../../results/debounce_ablation.csv`: filter Clear (s)=1.5; x=Onset (s), y=Total Violation Events | Plot (0,102), (1,27), (2,13), (3,7). Caption: 'Archived opened-event counts at fixed 1.5-s clearance; event correctness was not independently adjudicated.' |
| Included Table V / suggested timing plot | `../../results/latency_breakdown.csv`: device and five stage columns | Stacked bars in ms, CPU/CUDA, labeled synthetic microbenchmark. `decode_ms` must be relabeled resize because no decode occurs in that timer. Do not label GPU RTX 3050 without provenance. |
| Suggested class AP plot | `rechecked_test_metrics.csv`: exclude Overall; class vs AP50 and AP50-95 | Paired bars, y-axis [0,1]; optional supports from Table I. No statistical error bars until bootstrap or repeated-run data exist. |
| Suggested training trajectory | `checkpoint_history.csv`: epoch, metrics/mAP50(B), metrics/mAP50-95(B), train/box_loss, val/box_loss | Separate metric and loss panels; annotate 'retained checkpoint history'. Do not use adjacent original 3-row results.csv as this run. Do not label epoch 83 'best' without selection-log reconciliation. |
| Suggested leakage panel | `test_hash_pairs.csv` and `val_hash_pairs.csv`: distance<=3, image, nearest_train | Read corresponding images from `../../ppe_monitor/train/data/ppe_dataset/images/{split}`. Show both images with names and hash distances, with human similarity judgment clearly separate. |
| Deferred temporal trace | `../../results/flicker_track_log.csv`: timestamp, raw_status, debounced_status; corresponding selected track in `track_log_all.csv` | First reconcile track identity, missing-frame treatment, timestamps, and run provenance. Do not reuse the original Fig. 2 caption automatically. |
| Deferred confusion matrix | `../../results/test_confusion_matrix.csv` and evaluator's matrix convention | The export labels its index 'True', although Ultralytics detection matrices conventionally index predicted classes by rows. Confirm from the installed evaluator and regenerate from the same fresh run before publication. |

Additional publication figures require new data: independent ownership error examples with adjudicated labels; matched event precision/recall and physical-onset delay; genuine video latency distributions; scene-disjoint baseline comparisons. Those cannot be created honestly from the current descriptive tables.
