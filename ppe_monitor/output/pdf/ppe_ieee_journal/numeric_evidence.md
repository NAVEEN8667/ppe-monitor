# Numeric evidence ledger

Every substantive numerical claim in the revised paper is classified below. Equation indices, table/section numbers, citation indices, author metadata, software/model names, and reference years/DOIs are identifiers rather than experimental measurements.

| Numbers / claim family | Source | Verification level |
|---|---|---|
| 171 test images; 1358/169/171 split; all class counts; 1072 test objects | Parsed actual split images and labels; `evidence_verified.json` | Fresh recount; each image has paired label |
| Original CHVG 1699; local 1698 | Ferdous/Ahsan primary article; local recount | Published source versus local files, explicitly distinguished |
| Every Table II entry; P=.9173, R=.8656, mAP50=.9223, mAP50-95=.5953 | `rechecked_test_metrics.csv`, `recheck_run.log` | Fresh complete 171-image inference run; unrounded values retained |
| conf=.001, NMS IoU=.7, batch=8, imgsz=640 | `recheck_model.py` and run log | Explicit fresh run arguments |
| Python 3.14.7, Torch 2.14.1+cpu, Ultralytics 8.4.171 | `checkpoint_verified.json` runtime | Read executing runtime |
| AP matching .50; .50 to .95 step .05 | Installed Ultralytics evaluation code and metric definitions | Definition, not fitted result |
| Confidence .30, NMS .45, target 15 FPS, resize 640, thresholds 2.0/1.5 s | `config.yaml` and video path | Code/configuration verified, not a throughput promise |
| Tracker thresholds .25/.10 | Installed `.venv/Lib/site-packages/ultralytics/cfg/trackers/bytetrack.yaml` | Current inspected implementation; historical pin still needed |
| Padding .10; score threshold .25; height 40; soft-zone limits; slope 4; horizontal .5/1; capacities; epsilon 1e-6 | `utils/hungarian_assoc.py` | Actual function implementation |
| Seed 42 | `train/convert_dataset.py` default | Default documented; exact executed split manifest unresolved |
| 100 maximum epochs, patience 20, batch 16, size 640, seed 0, augmentation .5/1/.1/.5, version 8.4.120 | `checkpoint_verified.json` embedded train_args/version | Extracted checkpoint; configured settings only |
| 83 history entries | `checkpoint_history.csv` | Extracted retained history, not selected epoch |
| Zero exact byte duplicates; 4 test and 6 validation perceptual candidates; 64-bit, 9x8, distance<=3 | `verify_evidence.py`, hash pair CSVs, `evidence_verified.json` | Fresh MD5 and explicit LANCZOS difference-hash computation |
| 15 frames, 3 videos, 70 workers, 68 nonoccluded | `data/gt_association.json`; `evidence_verified.json` | JSON recount, not independent annotation authentication |
| Matching IoU .50 | `scripts/eval_association_ablation.py` | Evaluator code |
| Table III 100/76.98/87 and 100/81.75/89.96 | `results/association_ablation.csv` | Archived values re-read; not rerun; validity limits stated |
| 447 instances in the separate historical table | `results/association_ablation.md` | Historical descriptive population, not merged with 68-worker evaluation |
| Onset 0/1/2/3 and clearance .5/1.5/2.5; events 102/27/13/7 | `results/debounce_ablation.csv` | Archived counts re-read; not independently labeled accuracy |
| Reductions 0/73.5/87.3/93.1% | 100*(102-n)/102 | Fresh arithmetic with clearance fixed at 1.5 s |
| 91 tracks, 116 fragments, 7 heuristic switches, 6 real clips and 1 synthetic clip | `results/tracking_stability.csv`, excluding synthetic and aggregate rows | Fresh sums of archived per-clip rows; not independently re-tracked |
| All Table V values; total 129.10/15.69 ms; throughput 7.7/63.7 FPS | `results/latency_breakdown.csv` | Archived means; stage sums and reciprocal throughput arithmetic checked |
| 640x640 synthetic input, 2 workers, 2 items, warmups 10/20 and iterations 30/100 | `scripts/benchmark_latency.py` | Code procedure; historical execution log still needed |

The detector checkpoint SHA-256 is `37b70b67dede82f0fb6e095c9e344bd646b1d2957c709b7653914f371510b6f4`. The weights are not bundled in the manuscript package.

Numbers omitted as unresolved include: claimed 167-image reduced-set metrics, hardware capacities, selected epoch 83, 0.51-s physical alert latency, independently measured 100% event precision/zero false alarms, and unsupported tracking lifespan aggregates. Those are documented in the audit rather than silently substituted.
