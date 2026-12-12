"""Step 14c: external transfer of the frozen rules (protocol Sections 4.5 and 13.2), Backbone A only (deviation P2).

For one external cohort:
  1. Load the frozen step-12 bundle (hash-checked against the pre-test addendum) and build label-free
     image-only features (history absent, so the image-only head is used, Section 7.1).
  2. Local recalibration: on the cohort's recalibration set (a development role, labels allowed), run Learn
     then Test on the SAME frozen scores and the SAME frozen 201-point grids for every method, task and target.
  3. Decide: apply the source rules (fit12, every calibrator) and the local LTT rules to the external test
     set without labels; save the decisions and their sha256.
  4. Only then read the external test labels and report, per rule: realised risk, referral, bootstrap 95 % CIs,
     and attainment of the target (point and one-sided upper bound).

Heads, scores, grids and targets are never refitted. External test labels are never used for recalibration
(Section 14.4).

Usage (NIH):  python 14c_external_transfer.py nih <nih folder> <nih folder>/fit12
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_fit_calibrate as F  # noqa: E402
import r1_locked_test as T  # noqa: E402
from r1_common import LABELS, sha256_file  # noqa: E402

BUNDLE_SHA256 = "2c7f450d3b2dcefe011738ed82e4174928eb400a4e197479d45fbd94ac1fa791"   # pre-test addendum
TARGETS_SHA256 = "fd2fa85193a89274952b2f7b5c096db4b855dbb4cc00c51a571ad3e231269196"
BACKBONE = "A"
METHODS_EXT = tuple(m for m in F.METHODS if m != "ORACLE")

# NIH labels mapped to CheXpert observations (Section 4.6); all others are masked
NIH_MAP = {"No Finding": "No Finding", "Cardiomegaly": "Cardiomegaly", "Edema": "Edema",
           "Consolidation": "Consolidation", "Pneumonia": "Pneumonia", "Atelectasis": "Atelectasis",
           "Pneumothorax": "Pneumothorax", "Effusion": "Pleural Effusion"}
# tasks defined on a cohort: NIH lacks 6 of the 14 observations, so the burden tasks (all 14) are not defined there
COHORT_TASKS = {"nih": ("K_primary", "K_earlier4", "K_ptx")}


def ext_features(ids, emb, txt_dim):
    n = len(ids)
    ids = np.asarray(ids).astype(str)
    return {"role": "EXTERNAL", "study": ids, "subject": ids, "view": np.full(n, "NA"),
            "img": np.asarray(emb, np.float32), "text": np.zeros((n, txt_dim), np.float32),
            "present": np.zeros(n, bool), "key": F.tie_key(ids)}


def nih_labels(finding_strings):
    y = np.zeros((len(finding_strings), len(LABELS)))
    m = np.zeros_like(y)
    for j, lab in enumerate(LABELS):
        if lab in NIH_MAP.values():
            m[:, j] = 1
    for i, s in enumerate(finding_strings):
        for f in s.split("|"):
            if f in NIH_MAP:
                y[i, LABELS.index(NIH_MAP[f])] = 1
    return y, m


def load_bundle(fit12):
    import joblib
    fit12 = Path(fit12)
    assert sha256_file(fit12 / "bundle.joblib") == BUNDLE_SHA256, "bundle.joblib is not the registered one"
    assert sha256_file(fit12 / "targets.json") == TARGETS_SHA256, "targets.json is not the registered one"
    return joblib.load(fit12 / "bundle.joblib")["models"][BACKBONE], json.loads((fit12 / "targets.json").read_text())


def local_ltt_rules(model, feats, y, m, targets, tasks):
    """Section 13.2: LTT on the external recalibration set, frozen scores and grids."""
    loss = F.losses(F.predict(model, feats)[0], y, m)
    base = F.base_scores(model, feats)
    rules, report = [], []
    for task in tasks:
        sc = F.task_scores(model, feats, task, base)
        for meth in METHODS_EXT:
            ts, tk = model["grids"][task][meth]
            A = F.answered(sc[meth], feats["key"], ts, tk)
            L = loss[task][:, None] * A
            for alpha in targets["alphas"][task]:
                g = F.ltt_index(L, alpha)
                rules.append({"task": task, "method": meth, "calibrator": "local_ltt", "alpha": alpha,
                              "index": g, "ts": float(ts[g]), "tk": float(tk[g])})
                report.append({"task": task, "method": meth, "alpha": alpha, "index": g,
                               "recal_referral": float(1 - A[:, g].mean()), "recal_risk": float(L[:, g].mean())})
    return rules, report, {t: float(loss[t].mean()) for t in tasks}


def decide(model, rules_local, feats, tasks):
    """Every source rule (fit12) and every local rule, applied without labels."""
    src = F.apply_rules(model, feats)
    names, cols = [], []
    for name, a in src.items():
        if name.split("|")[0] in tasks:
            names.append("source|" + name)
            cols.append(a)
    sc = {t: F.task_scores(model, feats, t) for t in tasks}
    for r in rules_local:
        names.append(f"local|{r['task']}|{r['method']}|local_ltt|{r['alpha']}")
        cols.append(F.answered(sc[r["task"]][r["method"]], feats["key"], np.array([r["ts"]]), np.array([r["tk"]]))[:, 0])
    return names, np.array(cols, bool)


def run_nih(root, fit12):
    root, out = Path(root), Path(root) / "fit14_nih"
    out.mkdir(exist_ok=True)
    model, targets = load_bundle(fit12)
    tasks = COHORT_TASKS["nih"]
    txt_dim = model["atyp"]["txt_scaler"].n_features_in_
    # cohorts: test = official test patients minus the exploratory 6,000; recalibration = exploratory train_val patients
    ex = np.load(root / "nih_embeddings.npz", allow_pickle=False)
    ex_pat = ex["patient"].astype(int)
    tv_images = set((root / "train_val_list.txt").read_text().split())
    recal = np.array([img in tv_images for img in ex["image"]])
    te = np.load(root / "nih_test_embeddings.npz", allow_pickle=False)
    keep = ~np.isin(te["patient_id"].astype(int), ex_pat)
    log = {"n_test_all": int(len(keep)), "n_test_excluded_exploratory": int((~keep).sum()),
           "n_test": int(keep.sum()), "n_recal": int(recal.sum())}
    F.log("NIH cohorts:", log)
    # encoder consistency: excluded test patients whose image is the same file as in the exploratory npz
    same = {img: i for i, img in enumerate(ex["image"])}
    pairs = [(same[img], j) for j, img in enumerate(te["image_index"]) if img in same]
    if pairs:
        a, b = ex["feats"][[p[0] for p in pairs]], te["emb"][[p[1] for p in pairs]]
        log["encoder_check"] = {"n_same_images": len(pairs), "max_abs_diff": float(np.abs(a - b).max()),
                                "min_cosine": float(((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)).min())}
        F.log("encoder check vs exploratory embeddings:", log["encoder_check"])
    # 2. local recalibration (development role)
    fr = ext_features(ex["image"][recal], ex["feats"][recal], txt_dim)
    rules_local, recal_report, recal_answer_all = local_ltt_rules(
        model, fr, ex["y"][recal], ex["mask"][recal], targets, tasks)
    log["recal_answer_all_risk"] = recal_answer_all
    # 3. decide on the test set (no labels)
    ft = ext_features(te["image_index"][keep], te["emb"][keep], txt_dim)
    names, A = decide(model, rules_local, ft, tasks)
    dec = out / "decisions_nih.npz"
    np.savez_compressed(dec, names=np.array(names), answered=A, image_index=ft["study"])
    pre = {"decisions_sha256": sha256_file(dec), "n_rules": len(names), "cohort": log,
           "local_rules_sha256": hashlib.sha256(json.dumps(rules_local, sort_keys=True).encode()).hexdigest()}
    (out / "pre_label_record.json").write_text(json.dumps(pre, indent=1))
    F.log("decisions saved before reading NIH test labels:", pre["decisions_sha256"][:16])
    # 4. now the test labels
    y, m = _finding_labels(root, ft["study"])
    p_test = F.predict(model, ft)[0]
    loss = F.losses(p_test, y, m)
    results = {"cohort": log, "pre_label_record": pre, "answer_all_risk": {t: float(loss[t].mean()) for t in tasks},
               "recalibration_report": recal_report, "rules": {}}
    for task in tasks:
        sel = [i for i, n in enumerate(names) if n.split("|")[1] == task]
        tab, _ = T.rule_table([names[i] for i in sel], A[sel].astype(float), loss[task], ft["study"],
                              lambda n: None if n.split("|")[4] == "None" else float(n.split("|")[4]))
        for n, row in tab.items():
            if row["alpha"] is not None and "eqrisk" not in n and "CTRI_PUBLISHED" not in n:
                row["meets_alpha"] = row["risk"] <= row["alpha"]
                row["upper_meets_alpha"] = row["risk_upper95_one_sided"] <= row["alpha"]
        results["rules"].update(tab)
    att = {}
    for n, row in results["rules"].items():
        if "meets_alpha" in row:
            key = n.split("|")[0] + "_" + n.split("|")[3]
            a = att.setdefault(key, {"cells": 0, "met": 0, "upper_met": 0})
            a["cells"] += 1
            a["met"] += int(row["meets_alpha"])
            a["upper_met"] += int(row["upper_meets_alpha"])
    results["attainment"] = att
    (out / "results_nih.json").write_text(json.dumps(results, indent=1))
    F.log("attainment:", att)
    return results


def _finding_labels(root, image_ids):
    by_img = {r["Image Index"]: r["Finding Labels"]
              for r in csv.DictReader(open(Path(root) / "Data_Entry_2017_v2020.csv", encoding="utf-8"))}
    return nih_labels([by_img[i] for i in image_ids])


if __name__ == "__main__":
    cohort, root, fit12 = sys.argv[1:4]
    assert cohort == "nih", "only the NIH cohort is implemented so far"
    run_nih(root, fit12)
