"""Post-unseal fix P8: the label-quality check of protocol Section 13.3 on the MIMIC official test (SECONDARY_TEST).

Step 10b skipped the radiologist label file `mimic-cxr-2.1.0-test-set-labeled.csv` because one of the 14 label
columns was not found ("labels_routed": {"radiologist_report:skipped_header_mismatch": 1}). So the locked test
(step 13) found no radiologist labels and the Section 13.3 outputs are missing from results.json. This script
computes them exactly as r1_locked_test.evaluate would have (same kappa rule, same per-rule risks), from:
  - the frozen step-13 decisions fit13/decisions_{bb}_SECONDARY_TEST.npz (hash-checked against fit13_manifest),
  - the frozen step-12 bundle (hash-checked against the pre-test addendum) for the predictions,
  - the CheXpert-labeller labels via the sealed file (already unsealed by step 13),
  - the raw radiologist file read here, with only the column-name mapping documented below.
No decision, threshold or confirmatory result changes.

Usage: run(root, raw_csv) where root has arrays/SECONDARY_TEST.npz (+_dense.npy), fit12/, fit13/, labels/,
prepare_manifest.json and osf_addendum.json (the notebook-13 working layout).
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_fit_calibrate as F  # noqa: E402
import r1_locked_test as T  # noqa: E402
from r1_common import LABELS, json_write, sha256_file  # noqa: E402

ROLE = "SECONDARY_TEST"
# the radiologist file's name for a CheXpert observation, where it differs (the only accepted difference)
COLUMN_ALIASES = {"Lung Opacity": ("Airspace Opacity",)}


def radiologist_labels(raw_csv: Path, study_ids):
    with open(raw_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        col = {}
        for lab in LABELS:
            hit = [c for c in (lab,) + COLUMN_ALIASES.get(lab, ()) if c in header]
            if not hit:
                raise ValueError(f"radiologist file has no column for {lab!r}; header: {header}")
            col[lab] = hit[0]
        sid = "study_id" if "study_id" in header else None
        if sid is None:
            raise ValueError(f"no study_id column; header: {header}")
        rows = {r[sid].strip().lstrip("s"): r for r in reader}
    y = np.zeros((len(study_ids), len(LABELS)), np.float32)
    m = np.zeros_like(y)
    for i, st in enumerate(study_ids):
        r = rows.get(str(st).lstrip("s"))
        if r is None:
            continue
        for j, lab in enumerate(LABELS):
            v = (r[col[lab]] or "").strip()
            val = float(v) if v else 0.0          # blank = negative, -1 = masked (as read_sealed)
            if val == -1.0:
                continue
            m[i, j] = 1.0
            y[i, j] = float(val == 1.0)
    has = np.array([str(s).lstrip("s") in rows for s in study_ids])
    mapping = {lab: c for lab, c in col.items() if c != lab}
    return y, m, has, {"columns_mapped": mapping, "rows_in_file": len(rows)}


def run(root, raw_csv) -> dict:
    import joblib
    root, raw_csv = Path(root), Path(raw_csv)
    add = json.loads((root / "osf_addendum.json").read_text())
    for name, h in add["sha256"].items():
        if sha256_file(root / "fit12" / name) != h:
            raise PermissionError(f"fit12/{name} is not the registered file")
    man = json.loads((root / "fit13" / "fit13_manifest.json").read_text())
    bundle = joblib.load(root / "fit12" / "bundle.joblib")
    out = {"protocol": "ARG-JMI-R1", "fix": "P8", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "raw_file_sha256": sha256_file(raw_csv), "backbones": {}}
    for bb, model in bundle["models"].items():
        dec = root / "fit13" / f"decisions_{bb}_{ROLE}.npz"
        if sha256_file(dec) != man["sha256"][dec.name]:
            raise PermissionError(f"{dec.name} differs from the step-13 manifest")
        with np.load(dec, allow_pickle=False) as z:
            names, A_all, dec_ids = list(z["names"]), z["answered"].astype(float), z["study_id"].astype(str)
        feats = F.load_features(root, ROLE, bb)
        assert np.array_equal(dec_ids, feats["study"]), "decision rows do not match the features"
        p = F.predict(model, feats)[0]
        y, m, _ = T.read_sealed(root, feats["study"], "chexpert")
        loss = F.losses(p, y, m)
        yr, mr, hr, info = radiologist_labels(raw_csv, feats["study"])
        # --- identical to r1_locked_test.evaluate (Section 13.3) from here
        kap = {}
        for j, lab in enumerate(LABELS):
            k = hr & (m[:, j] > .5) & (mr[:, j] > .5)
            if k.sum() >= 20:
                kap[lab] = {"n": int(k.sum()), "kappa": T.kappa(y[k, j], yr[k, j])}
        lr = F.losses(p, yr, mr)
        res = {"studies": int(hr.sum()), "patients": int(len(set(feats["subject"][hr]))), "kappa": kap,
               "answer_all_risk_chexpert": float(loss["K_primary"][hr].mean()) if hr.any() else None,
               "answer_all_risk_radiologist": float(lr["K_primary"][hr].mean()) if hr.any() else None,
               "primary_rules": {n: {"risk_chexpert": float((A_all[i] * loss["K_primary"])[hr].mean()),
                                     "risk_radiologist": float((A_all[i] * lr["K_primary"])[hr].mean()),
                                     "referral": float(1 - A_all[i][hr].mean())}
                                 for i, n in enumerate(names) if n.startswith("K_primary|") and "|ltt|" in n},
               **info}
        out["backbones"][bb] = res
        F.log(f"{bb}: {res['studies']} studies with radiologist labels; kappa for {len(kap)} findings")
    dest = root / "fit14_radiologist"
    dest.mkdir(exist_ok=True)
    json_write(dest / "results_radiologist.json", out)
    return out
