"""Self-test for r1_radiologist_check (fix P8) on synthetic data: full step 12 + step 13, then a raw radiologist
file whose header says "Airspace Opacity", as in MIMIC-CXR 2.1.0. No patient data is read.

    python selftest_r1_radiologist_check.py
"""
import csv
import gzip
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import r1_fit_calibrate as F  # noqa: E402
import r1_locked_test as T  # noqa: E402
import r1_radiologist_check as RC  # noqa: E402
import selftest_r1_fit_calibrate as S  # noqa: E402
import selftest_r1_locked_test as ST  # noqa: E402
from r1_common import LABELS, sha256_file  # noqa: E402


def main():
    root = Path(tempfile.mkdtemp(prefix="r1_p8_"))
    try:
        S.make_synthetic_root(root, {"FIT": 2000, "TUNE": 600, "GATE_FIT": 1500, "CALIBRATION": 1500,
                                     "PRIMARY_TEST": 1500, "SECONDARY_TEST": 600}, sealed=True)
        F._LABEL_CACHE.clear()
        F.run(root, ("A", "B"), n_jobs=4)
        # the synthetic sealed file holds radiologist rows; strip them, as the real step 10b did
        p = root / "labels" / "labels_SEALED_TEST_PRIVATE.csv.gz"
        with gzip.open(p, "rt", newline="") as f:
            rows = list(csv.reader(f))
        rad = [r for r in rows[1:] if r[0] == "radiologist_report"]
        assert rad, "synthetic root has no radiologist rows"
        with gzip.open(p, "wt", newline="") as f:
            csv.writer(f).writerows([rows[0]] + [r for r in rows[1:] if r[0] != "radiologist_report"])
        ST.sealed_labels(root)
        code = {f: sha256_file(Path(T.__file__).parent / f) for f in ("r1_locked_test.py", "r1_fit_calibrate.py", "r1_common.py")}
        add = {"protocol_locked_commit": "selftest", "osf_addendum_url": "selftest",
               "sha256": {n: sha256_file(root / "fit12" / n) for n in T.DECISION_FILES}, "code_sha256": code,
               "test_inputs_sha256": {n: sha256_file(root / "arrays" / n) for n in T.TEST_INPUTS}}
        (root / "osf_addendum.json").write_text(json.dumps(add))
        res13 = T.run(root, fetch=ST.fake_osf(add))
        assert "radiologist_labels" not in res13["backbones"]["A"]["SECONDARY_TEST"], "step 13 should have none"
        # raw radiologist file as published: "Airspace Opacity", study ids prefixed with "s" in some rows
        raw = root / "meta" / "mimic-cxr-2.1.0-test-set-labeled.csv"
        hdr = ["study_id"] + ["Airspace Opacity" if l == "Lung Opacity" else l for l in LABELS]
        with open(raw, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(hdr)
            for k, r in enumerate(rad):
                w.writerow([("s" if k % 2 else "") + r[2]] + r[3:])
        out = RC.run(root, raw)
        a = out["backbones"]["A"]
        assert a["studies"] > 0 and a["columns_mapped"] == {"Lung Opacity": "Airspace Opacity"}, a["columns_mapped"]
        assert a["kappa"] and a["primary_rules"], "missing outputs"
        print(f"  ok   {a['studies']} studies, kappa for {len(a['kappa'])} findings, {len(a['primary_rules'])} rules")
        # a second unexpected column difference is refused
        bad = root / "meta" / "bad.csv"
        bad.write_text(raw.read_text().replace("Pneumothorax", "PTX", 1))
        try:
            RC.run(root, bad)
            raise AssertionError("accepted an unknown column difference")
        except ValueError as e:
            print("  ok   refused unknown column difference:", str(e)[:60])
        # tampered decisions are refused
        d = root / "fit13" / "decisions_A_SECONDARY_TEST.npz"
        z = dict(np.load(d))
        z["answered"] = ~z["answered"]
        np.savez_compressed(d, **z)
        try:
            RC.run(root, raw)
            raise AssertionError("accepted altered decisions")
        except PermissionError as e:
            print("  ok   refused altered decisions:", str(e)[:60])
        print("ALL P8 SELF-TESTS PASSED")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
