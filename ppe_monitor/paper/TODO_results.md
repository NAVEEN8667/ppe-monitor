# Paper TODO and Empirical Verification Tracker

This document tracks every pending experimental input, author detail, and unverified reference required before the final manuscript submission.

---

## 1. Pending Author & Institutional Details
- [ ] **Author Names & Co-Authors:** Lead author: `Praneetha R S`. Add project guide, faculty supervisor, and department at Kongu Engineering College.
- [ ] **Target Venue:** IEEE Conference / Journal name, template choice (`IEEEtran` double-column), page limit (8 pages).

---

## 2. Pending Training Provenance (Instruction 7)
- [x] **Provenance Details**: Validate training epochs (best checkpoint at epoch 83, `best.pt` history ends at best epoch) and check argument tracking in `train_args`. Hardware (AWS EC2 g4dn.xlarge, NVIDIA T4 GPU) added as author-reported. Training time remains not recorded.

---

## 3. Pending Ground Truth Annotations (Instructions 1 & 3)
- [ ] **PPE-to-Worker Association Ground Truth (`data/gt_association.json`):**
  - Needed to replace descriptive distribution stats with true assignment accuracy (Precision, Recall, F1, cross-worker misattribution).
  - *Tool to produce:* Run `python scripts/label_ground_truth.py --mode association --num-frames 20`.
- [ ] **Temporal Violation Ground Truth (`data/gt_violations.json`):**
  - Needed to report event-level precision, recall, false alarms per minute, and mean alert latency in Table III.
  - *Tool to produce:* Run `python scripts/label_ground_truth.py --mode violations --video data/videos/10810476-hd_1920_1080_30fps.mp4`.

---

## 4. Reference Verification Status (Instruction 6)
I do not have internet access and therefore cannot verify these references. Their existence and DOIs remain unverified.
- [ ] Fang et al. (2018) -- DOI: `10.1016/j.autcon.2018.02.022` (Unverified)
- [ ] Mneymneh et al. (2018) -- DOI: `10.1016/j.autcon.2018.06.012` (Unverified)
- [ ] Wu et al. (2019) -- DOI: `10.1016/j.autcon.2019.102877` (Unverified)
- [ ] Nath et al. (2020) -- DOI: `10.1016/j.autcon.2020.103085` (Unverified)
- [ ] Delhi et al. (2020) -- DOI: `10.1016/j.ssci.2020.104803` (Unverified)
- [ ] Xiao et al. (2021) -- DOI: `10.1016/j.autcon.2020.103478` (Unverified)
- [ ] Zhang et al. (2022, ByteTrack) -- DOI: `10.1007/978-3-031-20074-8_1` (Unverified)
- [ ] Kuhn (1955, Hungarian) -- DOI: `10.1002/nav.3800020109` (Unverified)
- [ ] Redmon et al. (2016, YOLO) -- DOI: `10.1109/CVPR.2016.91` (Unverified)
- [ ] Bewley et al. (2016, SORT) -- DOI: `10.1109/ICIP.2016.7533003` (Unverified)
- [ ] Wojke et al. (2017, DeepSORT) -- DOI: `10.1109/ICIP.2017.8296962` (Unverified)
- [ ] Li et al. (2020) -- DOI: `10.1016/j.ssci.2020.104780` (Unverified)
- [ ] Bernardin & Stiefelhagen (2008, CLEAR MOT) -- DOI: `10.1155/2008/246309` (Unverified)
- [ ] Lin et al. (2014, MS COCO) -- DOI: `10.1007/978-3-319-10602-1_48` (Unverified)
- [ ] Everingham et al. (2010, PASCAL VOC) -- DOI: `10.1007/s11263-009-0275-4` (Unverified)

*Unverified / Pending Citations:* All citations are unverified.
