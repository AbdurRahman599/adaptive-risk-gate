# ARG-JMI-R1: deviations and implementation details (protocol Section 15)

The registered protocol is `ARG-JMI-R1_protocol_v2.pdf` (sha256 `4724eddc5334a20b0b61292487a453481671ce91fd1ae63a9fd9892abe347d44`). It is recorded in OSF registration update 10.17605/OSF.IO/J54K8, submitted 2026-12-11 09:52:50 UTC and approved 09:53 UTC. That PDF is frozen. Every later change or clarification is listed here, with a date and whether any test data had been seen. This file goes into the pre-test addendum.

## Deviations

| # | Date (UTC) | What | Test data seen? | Impact |
|---|---|---|---|---|
| D1 | 2026-12-09/10 | 4,068 PRIMARY_TEST images were embedded (label-free, frozen encoders) before the first registration; disclosed in protocol Section 0. | Images only; no labels, no scores | None on labels or thresholds; disclosed |
| D2 | 2026-12-11 | The exploratory "selective history request" supplement (Section 13.5) is **not run**. It needs a separate budget-price and request-cost model that was never implemented, and it is exploratory. Dropped before any test scoring. | No | None on H1–H3 |
| D3 | 2026-12-11 | Step 12 ran on Colab (CPU) rather than locally. Code, data and seeds are unchanged. | No | None |
| D4 | 2026-12-11 | Step 12 started at 10:23:51 UTC (Colab log), 30 min **after** the protocol v2 update was approved (09:53 UTC). It was blocked in code until then. Not a deviation; recorded for the timeline. | No (development roles only) | None |
| N2 | 2026-12-11 | Note, not a deviation: Backbone B image-only heads selected C = 1e-4, the lower end of the registered grid. Image+history: 3e-4. Kept and reported. | No | Reported |
| N3 | 2026-12-11 | Step 12 ran with Python 3.13.18, numpy 2.4.6, scikit-learn 1.6.1, joblib 1.6.0 (fit12_manifest). Step 13 installs the same scikit-learn/joblib and checks numpy. | No | None |
| N1 | 2026-12-11 | Note, not a deviation: the image-only Backbone A heads selected C = 0.1, the upper end of the registered grid. TUNE macro log-loss was 0.20374 at C = 0.1 vs 0.20420 at 0.03. The registered grid was kept, and this is reported. | No | Reported |

## Implementation details fixed before test scoring (no change to registered choices)

- **Locked-test order (code `r1_locked_test.py`):**
  - The addendum hashes for `targets.json`, `thresholds.json`, `calibration_report.json`, `bundle.joblib` and the three code files are verified.
  - Every rule is applied to the test roles without labels. The decisions are saved and hashed (`pre_unseal_record.json`).
  - Only then are the sealed labels opened.
  - A second evaluation needs a written reason, and both results are kept.
- **Bootstrap:**
  - 10,000 replicates, seed 20261208. The same resamples are used for every method, so the comparisons are paired.
  - PRIMARY_TEST resamples patients (one study each). SECONDARY_TEST resamples patients with all of their studies.
- **H1 one-sided upper bound:** the 95th percentile of the bootstrap distribution of R̂.
- **H2:** the one-sided upper bound is the 95th percentile of the bootstrap distribution of the referral difference.
- **H3 two-sided p:** min(1, 2·min(P*(d ≤ 0), P*(d ≥ 0)) + 2/(B+1)), Holm across the 5 comparators.
- **Conformal triage as published:** compared with its own conditional target (critical positives among released). It is not counted in the population-risk attainment tables.
- **Secondary metrics:**
  - False-positive fraction: for each answered patient, the fraction of observed-negative findings predicted positive at 0.5, averaged over answered patients.
  - ECE: 10 equal-width bins.
  - κ per finding is reported only for findings with at least 20 studies observed in both label sources.
- **Subgroups (Section 13.4):**
  - Sex and anchor age/year come from MIMIC-IV 3.1 `hosp/patients`. Age at study = anchor_age + (StudyDate year − anchor_year).
  - Race comes from `hosp/admissions`. Each admission's race string is mapped to White (WHITE*, PORTUGUESE), Black (BLACK*), Asian (ASIAN*), Hispanic/Latino (HISPANIC*, SOUTH AMERICAN), Unknown (UNKNOWN, UNABLE TO OBTAIN, PATIENT DECLINED TO ANSWER) or Other (everything else).
  - The patient's group is the most frequent known group over admissions; ties go to the earliest admission's group, and a patient with no known group is Unknown.
  - Unknown groups and groups below 100 patients are omitted. Rule fixed in `13a_demographics.py`.
- **NegBio sensitivity:** the same frozen decisions, re-scored against NegBio labels.

## Post-unseal (after the locked test, 2026-12-11; MIMIC test labels have been seen)

The locked test ran once: approved OSF addendum (submitted 2026-12-11T11:35:48 UTC) verified online; decisions hashed before unsealing; results.json sha256 992859a5ab5c2eed17e7ec0163ebea910d9ba61a834fea5aad6f1c53265227ab. Every row below was made with MIMIC test labels seen.

| # | Date (UTC) | What | Test data seen? | Impact |
|---|---|---|---|---|
| P1 | 2026-12-11 | Public copy of the registered protocol PDF deposited on Zenodo (10.5281/zenodo.25089528), byte-identical to the registered hash, as promised in the addendum. Code tag `protocol-locked` published on GitHub. | Yes (after the locked test) | None (record only) |
| P2 | 2026-12-11 | External cohorts are scored with **Backbone A only** (BiomedCLIP image-only head), as §4.5 specifies "image only". The existing recalibration embeddings are BiomedCLIP; DenseNet features for them would need the CheXpert Plus images again. Decided by the author. | Yes (MIMIC test) | Backbone B is not reported externally |
| P3 | 2026-12-11 | NIH lists and images come from the Hugging Face mirror `alkzar90/NIH-Chest-X-ray-dataset` (same mirror as the exploratory work). The lists match the official counts: 112,120 images; test 25,596 images / 2,797 patients; no patient overlap with train/val. Images are extracted per file from the zips (CRC-checked); sha256 per image in `nih_fetch_manifest.json`. | Yes (MIMIC test); no NIH labels used | None |
| P4 | 2026-12-11 | The exploratory NIH 6,000-patient sample is identified by its V19 rule: patients with a PA/AP image in zips 1–4 (9,232), ordered by sha256("nih:"+Patient ID), first 6,000. It is confirmed against the patient IDs in `nih_embeddings.npz` before exclusion. | Yes (MIMIC test) | Test patients in that sample are excluded (§4.5) |
| P5 | 2026-12-11 | NIH test images embedded on local CPU (as §4.5 specifies) with torch 2.14.1+cpu, open_clip 2.32.0, transformers 4.51.3. MIMIC used the same releases with the CUDA build (2.14.1+cu130; Kaggle 2.11.0+cu130 for later MIMIC roles). Only the build tag differs; the pinned weights are hash-checked. Identical images in the exploratory embeddings are compared as an encoder check (`results_nih.json`). | Yes (MIMIC test); no NIH labels | Reported |
| P6 | 2026-12-11 | NIH endpoints: K_primary, K_earlier4 and K_ptx only. All their critical findings are among the 8 mappable NIH labels (§4.6). The burden tasks need all 14 observations and are not defined on NIH. Source rules are reported for every calibrator; local recalibration uses LTT only (§13.2), on the frozen scores and grids. Test decisions are saved and hashed before NIH test labels are read. | Yes (MIMIC test) | Reported |
| P7 | 2026-12-11 | **The CheXpert gold external test (§4.5, §13.3) is not run: the data are unavailable.** The CheXpert test images and `test_labels.csv` (CheXlocalize release) could not be obtained. The Stanford AIMI dataset page (23c56a0d-…) never offered a download link. The Redivis CheXlocalize dataset (v1.0) holds heatmaps and annotations only. No CheXpert test data were downloaded or scored. The CheXpert Plus recalibration embeddings are therefore unused. External transfer rests on NIH; gold-label evidence rests on the MIMIC official-test radiologist labels (§13.3). | Yes (MIMIC test, NIH test) | Limitation: no external test with 5-radiologist consensus labels |
| P8 | 2026-12-11 | **Bug found after the locked test:** step 10b skipped the radiologist label file (`prepare_manifest`: `radiologist_report:skipped_header_mismatch = 1`; one label column named differently). So the §13.3 label-quality outputs were absent from the step-13 results. Fix: `r1_radiologist_check.py` computes them exactly as step 13 would, from the frozen step-13 decisions (hash-checked) and the registered model, accepting only the alias "Airspace Opacity" for "Lung Opacity". Reported as a post-unseal fix (§14.2); H1–H3 unaffected. | Yes | Secondary analysis restored |
| P9 | 2026-12-11 | Correction to P5: the MIMIC runtime move recorded in `kaggle_runtime_migration.json` (2026-12-10 16:59 UTC) changed the PyTorch release from 2.14.1+cu130 to 2.11.0+cu130, not only the build tag. open_clip 2.32.0, transformers 4.51.3, the pinned weights (hash-checked) and the preprocessing were unchanged. | No (record correction) | Reported (Supplementary Table S1, P5) |
| P10 | 2026-12-12 | Repository republished with the study's files only. The three evaluation-code files are unchanged (same sha256 as in the pre-test addendum). In the other scripts and notebooks, usage lines, comments, local paths and notebook instructions and messages were edited; the computations are unchanged. The commit and tag named in the addendum belong to the earlier repository history, which is not public; the sha256 of the three evaluation files is the verifiable link. | Yes (after the locked test) | None (record only) |
