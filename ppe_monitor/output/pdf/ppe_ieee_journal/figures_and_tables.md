# Figure and table provenance

| Item | Evidence |
|---|---|
| Fig. 1: processing architecture | utils/video_pipeline.py, utils/video_source.py |
| Fig. 2: spatial geometry | utils/hungarian_assoc.py; schematic, not an experimental image |
| Fig. 3 | Removed because the selected training epoch was not recorded |
| Fig. 4 | Replaced by the event-count table because the sweep is more compact as tabular evidence |
| Table I: dataset | Recounted label support from the prior audit |
| Table II: detector | rechecked_test_metrics.csv |
| Table III: status comparison | results/association_ablation.csv |
| Table IV: events | results/debounce_ablation.csv, clearance = 1.5 s |
| Table V: confidence comparison | evidence/video_conf_compare/summary.csv; matched 0.30 and 0.10 runs |
| Table VI: timing | results/latency_breakdown.csv; synthetic benchmark |

Source-relative paths refer to the original repository. Figure data snapshots are included in evidence/.
