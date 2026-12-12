# Referral rates of chest radiograph AI at prespecified risk targets for missed critical findings

This repository holds the analysis code and the aggregate results of a preregistered study. A chest radiograph classifier either releases an examination without review or refers it to a radiologist. The study asks how many examinations must be referred to keep missed critical findings at or below a set rate.

**Endpoint.** Risk is the percentage of all patients whose examination was released (not referred) with at least one critical miss: a critical finding (pneumothorax, edema, pleural effusion, consolidation or pneumonia) that is positive in the reference labels but predicted negative. Each method's referral threshold is calibrated to risk targets of 8% (primary), 5% and 4%. The release-all risk is the risk when every examination is released. The protocol and the code call a released examination "answered" (`answered()`, `answer_all_risk`) and the release-all risk the answer-all critical-miss rate.

**Methods compared.** Seven referral methods share the same data, classifiers and calibration procedure: uncertainty-based referral (the uncertainty gate, called U-gate in the protocol), abnormality triage (1 − p(No Finding)), and five established referral methods (maximum softmax probability, mean entropy, conformal ambiguity, conformal triage, and Mozannar–Sontag learning to defer). The four-signal gate, an extension of the uncertainty gate, is run as an ablation, so some tables and figures show eight methods.

## Registration

| Record | Link |
|---|---|
| Analysis protocol and pre-test addendum (OSF) | https://doi.org/10.17605/OSF.IO/J54K8 |
| Registered protocol PDF, archived copy (Zenodo) | https://doi.org/10.5281/zenodo.25089528 (also [`protocol/registered_protocol_v2.pdf`](protocol/registered_protocol_v2.pdf), sha256 `4724eddc…7d44`; registered as `ARG-JMI-R1_protocol_v2.pdf`) |
| Evaluation code frozen before the test cohort was opened | [`analysis/`](analysis/): `r1_common.py`, `r1_fit_calibrate.py` and `r1_locked_test.py`, identical to the sha256 hashes in the pre-test addendum |
| Deviations and implementation notes, dated | [`protocol/deviations_log.md`](protocol/deviations_log.md) |

The pre-test addendum records the sha256 of the evaluation code, the fitted models, the targets, the thresholds and the test feature files. The locked evaluation (`analysis/r1_locked_test.py`) refuses to run unless those hashes match and the addendum is approved on OSF. It applies every rule to the test cohorts without labels, saves and hashes the decisions, and only then opens the sealed test labels.

The addendum also names a git commit (`65b7f12`) and tag (`protocol-locked`) from an earlier repository history that is not public. The verifiable link between this repository and the registration is the sha256 of the three evaluation files above (deviation P10).

## Design

**Data.** MIMIC-CXR-JPG 2.1.0 (images and labeler output), MIMIC-CXR 2.1.0 (reports) and MIMIC-IV 3.1 (demographics), all on PhysioNet with credentialed access; and NIH ChestX-ray14, which is public.

**Cohorts.** Each MIMIC patient has one role.

| Role | Patients | Use |
|---|---|---|
| FIT | 19,962 | Classifier heads (patients from the earlier exploratory work) |
| TUNE | 487 | Regularization and temperature (official validation split) |
| GATE-FIT | 5,000 | Learned referral scores, threshold grid, targets |
| CALIBRATION | 5,000 (4,955 with images) | Threshold selection |
| PRIMARY TEST | 8,000 (7,971 with images) | Confirmatory evaluation |

GATE-FIT, CALIBRATION and PRIMARY TEST were drawn in a label-blind hash order from patients not recorded in the earlier exploratory work, and the primary test list was sealed before any model was fitted. The secondary cohorts are the official MIMIC-CXR test split (the 289 of its 293 patients with a frontal image; 184 of the 293 were in the earlier exploratory work, so it is not independent) and the NIH ChestX-ray14 official test list (2,586 patients), with local recalibration on the 5,789 training-list NIH patients from the earlier exploratory work.

**Models.** Backbone A, the primary model, uses frozen BiomedCLIP image features, BiomedBERT features of the clinical history where one is available, and a logistic head per finding. Backbone B is a DenseNet-121 fine-tuned on FIT. External cohorts use Backbone A with image-only heads.

**Calibration and statistics.** Thresholds are chosen with Learn then Test (Hoeffding–Bentkus p-values, fixed-sequence testing, δ = 0.10) over 201 candidate thresholds. Conformal risk control and the empirical threshold are run on the same grid for comparison. Confidence intervals come from 10,000 paired bootstrap replicates (seed 20261208), and the p-values for the five established comparators are Holm-adjusted.

## Repository layout

| Path | Contents |
|---|---|
| `analysis/` | The study code, in the step order below. `r1_*.py` are the library modules; `selftest_*.py` run the whole pipeline on synthetic data. `protocol_deviations_log.md` is the deviations log as filed with the pre-test addendum |
| `results/confirmatory/` | Aggregate results of the locked evaluation (`results.json`, `hypotheses.json`, `primary_table.csv`), the NIH transfer (`results_nih.json`), the label-quality check (`results_radiologist.json`), the run manifests, the pre-unseal and unseal records, and the tables and figures made from them |
| `protocol/` | Registered protocol PDF, the addendum text and the current deviations log, including the entries made after the test |

There is no patient-level data here. Identifiers, labels, features, decisions and sealed files stay under the PhysioNet data use agreement.

## Step order (`analysis/`)

| Step | File | What it does | Where it ran |
|---|---|---|---|
| 10a | `10a_seal_cohorts.py` | Exposure check, label-blind role assignment, sealing of the primary test patient list | local, standard library |
| 10b | `10b_fetch_embed.ipynb`, `r1_fetch_embed.py` | Role check, routing of the test labels into a sealed file, image and report download, embedding with the pinned encoders (no labels read for test roles) | GPU notebook |
| 11 | `11_densenet.ipynb`, `r1_densenet.py` | Backbone B fine-tuning on FIT, epoch selection on TUNE, feature extraction | GPU notebook |
| 12 | `12_fit_calibrate_colab.ipynb`, `r1_fit_calibrate.py` | Heads, temperatures, referral scores, grids, targets and thresholds, on development roles only | CPU notebook |
| 13a | `13a_demographics.py` | Sex, age and race groups for the subgroup audit (no finding labels read) | local |
| 13 | `13_locked_test_colab.ipynb`, `r1_locked_test.py` | Locked evaluation: hash and OSF checks, decisions before unsealing, endpoints and hypothesis tests | CPU notebook |
| 14a to 14c | `14a_nih_fetch.py`, `14b_nih_embed.py`, `14c_external_transfer.py` | NIH test cohort, embedding, MIMIC vs local thresholds with decisions hashed before labels are read | local CPU |
| 14d | `14d_radiologist_check_colab.ipynb`, `r1_radiologist_check.py` | Label-quality check against the MIMIC radiologist report labels, from the frozen decisions (deviation P8) | CPU notebook |
| 15 | `15_tables_figures.py` | Tables and draft figures from the aggregate results | local |

## Reproducing

Tables and draft figures from the aggregate results in this repository:

```sh
pip install numpy matplotlib
python analysis/15_tables_figures.py results/confirmatory
```

The tables and PNG files come out byte-identical; the PDFs differ only in their creation date. The figures in the paper were drawn from the same numbers with a different layout.

End-to-end tests on synthetic data (no patient data needed; a few minutes each):

```sh
pip install numpy scipy scikit-learn joblib
python analysis/selftest_r1_fit_calibrate.py
python analysis/selftest_r1_locked_test.py
python analysis/selftest_r1_radiologist_check.py
```

`requirements.txt` lists the versions used for the real run, including the encoders.

Check that the evaluation code matches the registered hashes:

```sh
sha256sum analysis/r1_locked_test.py analysis/r1_fit_calibrate.py analysis/r1_common.py
# c13199c7adf7eb08bbe8dcc42e6d97cb4ffb9c4171e81cccedc10e691a062443  analysis/r1_locked_test.py
# c0626d7eb6015b7b510186b54e018d20167301acdf3982bb31b1be2130000bf5  analysis/r1_fit_calibrate.py
# 11b99ee5f15741918e2f987eed3382757022fe0741375ff08908fd3018094640  analysis/r1_common.py
```

`.gitattributes` stores the analysis code and the results without line-ending conversion, so the files hash the same on every platform.

## Notes

- The three registered files are identical, byte for byte, to the hashed versions. In the other scripts and notebooks, only usage lines, comments, local paths and notebook instructions and messages were edited after the run; the computations are unchanged. Run manifests record the code hashes at run time, so they can differ from the files here.
- The registration documents use the code folder's original name, `revision/`. The protocol identifier `ARG-JMI-R1` appears in the registered documents, the code and the result files, and stays as it is because those files are hash-recorded.
- Earlier unpublished exploratory work on part of these data shaped the design. Its patients were excluded from all test cohorts except the official MIMIC-CXR test split, as far as the records allow, and none of its results are used here.
- A full rerun from the images needs credentialed PhysioNet access to MIMIC-CXR-JPG, MIMIC-CXR and MIMIC-IV. Each notebook lists the inputs it expects.

## License

See [LICENSE](LICENSE).
