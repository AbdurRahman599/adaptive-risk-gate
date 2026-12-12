# Referral rates of chest radiograph AI at prespecified risk targets for missed critical findings

This repository has the code and aggregate results of a preregistered study. A chest radiograph classifier either answers an examination or refers it to a radiologist, and the study asks how many examinations it has to refer to keep missed critical findings at or below a set rate.

Risk here is the percentage of all patients who leave with at least one missed critical finding (pneumothorax, edema, pleural effusion, consolidation or pneumonia) in an examination that was not referred. Each method's referral threshold is calibrated to risk targets of 8%, 5% and 4%.

Seven referral methods are compared on the same data, classifiers and calibration procedure: an uncertainty-based referral gate, abnormality-based triage (1 − p(No Finding)), and five published deferral methods (maximum softmax probability, mean entropy, conformal ambiguity, conformal triage, and Mozannar-Sontag learning to defer).

## Registration

| Record | Link |
|---|---|
| Analysis protocol and pre-test addendum (OSF) | https://doi.org/10.17605/OSF.IO/J54K8 |
| Registered protocol PDF, archived copy (Zenodo) | https://doi.org/10.5281/zenodo.25089528 (also [`protocol/registered_protocol_v2.pdf`](protocol/registered_protocol_v2.pdf), sha256 `4724eddc…d44`) |
| Evaluation code as frozen before the test cohort was opened | [`analysis/`](analysis/): `r1_common.py`, `r1_fit_calibrate.py` and `r1_locked_test.py`, identical to the sha256 hashes in the pre-test addendum |
| Deviations and implementation notes, dated | [`protocol/deviations_log.md`](protocol/deviations_log.md) |

The pre-test addendum records the sha256 of the evaluation code, the fitted models, the targets, the thresholds and the test feature files. The locked evaluation (`analysis/r1_locked_test.py`) refuses to run unless those hashes match and the addendum is approved on OSF. It applies every rule to the test cohorts without labels, saves and hashes the decisions, and only then opens the sealed test labels.

## Design

Data come from MIMIC-CXR-JPG 2.1.0 with its reports and MIMIC-IV 3.1 for demographics (both on PhysioNet, credentialed access), and from NIH ChestX-ray14, which is public.

MIMIC patients were split into disjoint roles in a label-blind hash order. FIT trained the classifier heads and TUNE (the official validation split) set regularisation and temperature. GATE-FIT (5,000 patients) trained the learned referral scores and set the threshold grids, and CALIBRATION (5,000 patients) selected the thresholds. The primary test cohort is 8,000 patients who had never been used, sealed before any model was fitted. The official MIMIC-CXR test split and the NIH official test list, with local recalibration, are secondary cohorts.

Backbone A, the primary model, uses frozen BiomedCLIP image features, BiomedBERT history features where a history is available, and a logistic head per finding. Backbone B is a DenseNet-121 fine-tuned on FIT.

Thresholds are chosen with Learn then Test (Hoeffding-Bentkus p-values, fixed-sequence testing, δ = 0.10) over 201 candidate thresholds. Conformal risk control and the plain empirical threshold are run on the same grid for comparison. Confidence intervals come from 10,000 paired bootstrap replicates (seed 20261208), and the five published comparators are Holm-adjusted.

## Repository layout

| Path | Contents |
|---|---|
| `analysis/` | The study code, in the step order below. `r1_*.py` are the library modules; `selftest_*.py` run the whole pipeline on synthetic data |
| `results/confirmatory/` | Aggregate results of the locked evaluation (`results.json`, `hypotheses.json`, `primary_table.csv`), the NIH transfer (`results_nih.json`), the label-quality check (`results_radiologist.json`), the pre-unseal and unseal records, and the tables and figures made from them |
| `protocol/` | Registered protocol PDF, the addendum text and the deviations log |

There is no patient-level data here. Identifiers, labels, features and sealed files stay under the PhysioNet data use agreement.

## Step order (`analysis/`)

| Step | File | What it does | Where it ran |
|---|---|---|---|
| 10a | `10a_seal_cohorts.py` | Exposure check, label-blind role assignment, sealing of the primary test list and test labels | local, standard library |
| 10b | `10b_fetch_embed.ipynb`, `r1_fetch_embed.py` | Image and report download; embedding with the pinned encoders (no labels read for test roles) | GPU notebook |
| 11 | `11_densenet.ipynb`, `r1_densenet.py` | Backbone B fine-tuning on FIT, epoch selection on TUNE, feature extraction | GPU notebook |
| 12 | `12_fit_calibrate_colab.ipynb`, `r1_fit_calibrate.py` | Heads, temperatures, referral scores, grids, targets and thresholds, on development roles only | CPU notebook |
| 13a | `13a_demographics.py` | Sex, age and race groups for the subgroup audit (no finding labels read) | local |
| 13 | `13_locked_test_colab.ipynb`, `r1_locked_test.py` | Locked evaluation: hash and OSF checks, decisions before unsealing, endpoints and hypothesis tests | CPU notebook |
| 14a to 14c | `14a_nih_fetch.py`, `14b_nih_embed.py`, `14c_external_transfer.py` | NIH test cohort, embedding, MIMIC vs local thresholds with decisions hashed before labels are read | local CPU |
| 14d | `14d_radiologist_check_colab.ipynb`, `r1_radiologist_check.py` | Label-quality check against the MIMIC radiologist report labels, from the frozen decisions (deviation P8) | CPU notebook |
| 15 | `15_tables_figures.py` | Tables and figures from the aggregate results | local |

## Reproducing

To regenerate the tables and figures from the aggregate results in this repository:

```sh
pip install numpy matplotlib
python analysis/15_tables_figures.py results/confirmatory
```

To run the end-to-end tests on synthetic data (no patient data needed):

```sh
pip install -r requirements.txt
python analysis/selftest_r1_fit_calibrate.py
python analysis/selftest_r1_locked_test.py
python analysis/selftest_r1_radiologist_check.py
```

To check that the evaluation code matches the registered hashes:

```sh
sha256sum analysis/r1_locked_test.py analysis/r1_fit_calibrate.py analysis/r1_common.py
# c13199c7adf7eb08bbe8dcc42e6d97cb4ffb9c4171e81cccedc10e691a062443  r1_locked_test.py
# c0626d7eb6015b7b510186b54e018d20167301acdf3982bb31b1be2130000bf5  r1_fit_calibrate.py
# 11b99ee5f15741918e2f987eed3382757022fe0741375ff08908fd3018094640  r1_common.py
```

`.gitattributes` stores `analysis/*.py` and `analysis/*.ipynb` without line-ending conversion, so the checked-out files hash the same on every platform.

The registration documents use the code folder's original name, `revision/`. The files in `analysis/` are the same, byte for byte. The protocol identifier `ARG-JMI-R1` appears in the registered documents, the code and the result files, and stays as it is because those files are hash-recorded.

An earlier exploratory analysis on part of these data shaped the design. Its patients were excluded from the primary test cohort and none of its results are used here.

A full rerun from the images needs credentialed PhysioNet access to MIMIC-CXR-JPG, MIMIC-CXR and MIMIC-IV. Each notebook lists the inputs it expects.

## License

See [LICENSE](LICENSE).
