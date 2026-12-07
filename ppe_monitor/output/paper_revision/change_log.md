# Change log

- Rewrote all substantive prose in a restrained, impersonal academic style and retained the requested seven-section IEEE structure.
- Replaced the original detector table with a fresh evaluation of the actual weights, including the omitted no-helmet class. Distinguished class AP from class-mean mAP.
- Replaced hard-zone containment equations with the code's containment × soft vertical prior × horizontal-center score; documented the separate no-helmet path and post-assignment rejection.
- Added an actual architecture diagram and a compact frame-to-event algorithm description.
- Corrected the CHVG citation and scoped related work to acknowledge prior worker-level and geometric reasoning systems. Removed unverifiable or unnecessary reference entries.
- Separated configured training settings, embedded checkpoint history, local training logs, and the fresh evaluation environment. Withheld an unsupported best-epoch claim.
- Recounted all dataset labels and images, recomputed exact-byte and perceptual split checks, and exposed unresolved scene independence.
- Replaced claims of proven association superiority with the saved 68-worker status comparison, where the two assignment methods tie.
- Reframed temporal results as descriptive event counts because the reference-generation script uses detector-derived intervals. Used constant clearance for the reduction percentage.
- Relabeled latency as an archived synthetic microbenchmark. Removed unverified hardware and full-service throughput claims.
- Documented application/evaluator time-base differences, unknown-state accumulation, the height-only visibility rule, and full-frame retention.
- Added explicit missing-data markers, a numeric evidence ledger, publication checks, and figure/table recommendations.

Original source files, manuscript, PDF, and historical result tables were preserved. New validation outputs are under this revision directory. The detector validator may refresh its ordinary dataset label cache; image and annotation content was not edited.
