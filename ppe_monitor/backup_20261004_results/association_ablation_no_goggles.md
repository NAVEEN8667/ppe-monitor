# PPE-to-Worker Association & Decision Policy Distribution

> **Note on Table Interpretation:** This table presents descriptive operational distribution statistics across test images, *not* an accuracy comparison against ground truth. Accuracy against ground truth (assignment precision, recall, and cross-worker misattribution) will be computed once `data/gt_association.json` is provided.

> **Dataset Class Note:** The dataset contains an explicit negative class for bare heads (`no-helmet`), but contains no negative class for unvested torsos (`no-vest`) or bare eyes (`no-goggles`). Consequently, under Policy B (positive evidence only), vest and goggles violations cannot be detected by construction.

| Method / Policy                                                                    |   Total Evaluated Workers |   Occluded Filtered (%) |   Helmet Viol. (%) |   Vest Viol. (%) |   Goggles Viol. (%) |   Worker Compliance Rate (% zero-violations) |
|:-----------------------------------------------------------------------------------|--------------------------:|------------------------:|-------------------:|-----------------:|--------------------:|---------------------------------------------:|
| 1. Nearest-box Proximity                                                           |                       447 |                    0    |              41.61 |            48.32 |               89.04 |                                        33.56 |
| 2. Containment-Only Bipartite                                                      |                       447 |                    0    |              28.86 |            56.82 |               87.25 |                                        37.81 |
| 3. Proposed Hungarian + Zone Prior + Tri-State (Default Policy: Missing=Violation) |                       447 |                    0.45 |              28.19 |            56.38 |               86.8  |                                        38.03 |
| 4. Proposed Hungarian + Zone Prior (Policy B: Positive Evidence Only)              |                       447 |                    0.45 |              28.19 |             0    |                0    |                                        71.81 |
