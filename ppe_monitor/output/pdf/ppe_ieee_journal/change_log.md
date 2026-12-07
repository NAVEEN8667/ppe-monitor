# Change Log

1. **Spatial-Score Diagnostics:**
   - Replaced Table III with "Composite-score diagnostics", identifying that the containment prior limits recall to 81.75\%, while removing it raises recall to 84.13\%. Multiplicative shrinkage between vertical and horizontal multipliers accounts for a smaller drop from 86.51\% to 84.13\%.
   - Rewrote Section V.C, Abstract, and Conclusion to explicitly state that the containment prior and multiplicative shrinkage limit recall, ruling out the acceptance threshold.
   
2. **Consistency Fixes:**
   - Section V.B was merged into Section V.A. The gap between person recall (0.9163) and no-helmet recall (0.8167) was highlighted as an observation of incomplete observations.
   - Reconciled Section V.D to correctly report 91 tracks and 120 fragmentations for the matched 7-video run at 0.30 confidence based on `video_conf_compare/summary.json`. The change from 0.30 to 0.10 was updated to +7 tracks, +2 events, and -19 fragmentations.
   - Updated Section V.E to explicitly clarify that the 91 tracks and 116 fragmentations apply to the six real-video rows from `tracking_stability.csv`.
   - Deleted unused canonical object detection references from the text and `references.bib`.
   
3. **Tone and Humanization:**
   - Cut remaining "rather than" constructions.
   - Re-verified no instances of "we", "our", "us", "I", "group", or "project".

4. **Evidence and Environment:**
   - Kept the Ultralytics version set to the exact value from the environment (`8.4.174`) based on the `pip freeze` and `test_evaluation_report.md`.
   
5. **Build and Checks:**
   - Compiled the paper using Tectonic to produce `main.pdf`.
   - Verified that all tracking numbers and calculations match the source JSON and CSV logs.
