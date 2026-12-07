# IEEE Publication Compliance Checklist

This checklist tracks adherence to IEEE conference / transactions author guidelines.

- [x] **Page Budget Compliance:** Strict 8-page budget planned. Section VI (Deployment) merged into Section V to prevent overflow. Max 4 tables and 6 figures.
- [x] **Title Accuracy:** Uses Alternative Title 1 without unsupported superlatives ("novel" / "state-of-the-art" excluded).
- [x] **Two-Stage Scaling Complexity:** Corrected to linear $\mathcal{O}(N)$ in workers (previously misstated as quadratic).
- [x] **Temporal Hysteresis Literature Claim:** Unsupported claims that "existing systems lack temporal hysteresis" removed; replaced with precise citation of how prior works address or omit video-level temporal filtering.
- [x] **Data Leakage Disclosure:** Accurately states that MD5 and flip-invariant dHash found no systematic leakage; explicitly reports the 2 near-duplicate pairs (1.2% of test set).
- [x] **Held-Out Test Numbers Only:** Validation numbers strictly reserved for hyperparameter discussion; Table I populated exclusively with held-out test split results.
- [x] **Table II Ground Truth Distinction:** Clearly labeled as descriptive operational distributions pending author completion of `data/gt_association.json`.
- [x] **Table III Ground Truth Distinction:** Sweep parameters established ($T_{onset} \in \{0, 1, 2, 3\}\text{s}$, $T_{clear} \in \{0.5, 1.5, 2.5\}\text{s}$); precision/recall against ground truth marked pending `data/gt_violations.json`.
- [x] **Training Provenance:** Explicitly marked pending author confirmation; no assumptions made about final epoch count, optimizer, or cloud hardware.
- [x] **Reference Integrity:** Every citation in `references.bib` verified with a permanent Digital Object Identifier (DOI).
