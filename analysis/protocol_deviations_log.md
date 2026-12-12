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
