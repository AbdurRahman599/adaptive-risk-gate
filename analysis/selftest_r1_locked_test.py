"""Self-test for step 13 (r1_locked_test) on synthetic data: lock refusal, decide-before-unseal, single run,
hypothesis outputs, label sensitivity, subgroups. No patient data is read.

    python selftest_r1_locked_test.py
"""
from __future__ import annotations

import csv
import gzip
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import r1_fit_calibrate as F  # noqa: E402
import r1_locked_test as T  # noqa: E402
import selftest_r1_fit_calibrate as S  # noqa: E402
from r1_common import LABELS, sha256_file  # noqa: E402


def sealed_labels(root: Path, seed=11):
    """Manifest, demographics and metadata for the sealed test labels written by make_synthetic_root(sealed=True)
    (same latent model as development, so a valid procedure must attain its targets on the test roles)."""
    rng = np.random.default_rng(seed)
    subjects = set()
    for role in ("PRIMARY_TEST", "SECONDARY_TEST"):
        with np.load(root / "arrays" / f"{role}.npz") as z:
            subjects |= set(z["subject_id"].tolist())
    p = root / "labels" / "labels_SEALED_TEST_PRIVATE.csv.gz"
    json.dump({"sha256": {"labels_sealed_test": sha256_file(p)}}, open(root / "prepare_manifest.json", "w"))
    (root / "demographics").mkdir()
    with open(root / "demographics" / "demographics_PRIVATE.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject_id", "sex", "anchor_age", "anchor_year", "race_group"])
        for s in sorted(subjects):
            w.writerow([s, rng.choice(["F", "M"]), rng.integers(20, 90), 2150, rng.choice(["White", "Black", "Asian"])])
    (root / "meta").mkdir()
    with gzip.open(root / "meta" / "mimic-cxr-2.0.0-metadata.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject_id", "study_id", "StudyDate"])
        for role in ("PRIMARY_TEST", "SECONDARY_TEST"):
            with np.load(root / "arrays" / f"{role}.npz") as z:
                for s, st in zip(z["subject_id"], z["study_id"]):
                    w.writerow([s, st, "21520101"])


def fake_osf(add, state="approved", drop=None):
    """Stand-in for the OSF API: the latest update's text holds the addendum's hashes (optionally one dropped)."""
    hashes = list(add["sha256"].values()) + list(add["code_sha256"].values()) + list(add["test_inputs_sha256"].values())
    text = " ".join(h for h in hashes if h != drop) + " commit " + add["protocol_locked_commit"]
    def fetch(url):
        if url.endswith("/registrations/j54k8/"):
            return {"data": {"relationships": {"latest_response": {"links": {"related": {"href": "LATEST"}}}}}}
        return {"data": {"attributes": {"reviews_state": state, "date_submitted": "2026-12-11T12:00:00Z",
                                        "revision_responses": {"72-49": text}}}}
    return fetch


def main():
    root = Path(tempfile.mkdtemp(prefix="r1_13_"))
    try:
        S.make_synthetic_root(root, {"FIT": 2500, "TUNE": 700, "GATE_FIT": 2000, "CALIBRATION": 2000,
                                     "PRIMARY_TEST": 4000, "SECONDARY_TEST": 600}, sealed=True)
        # SECONDARY_TEST: several studies per patient (clustered bootstrap)
        z = dict(np.load(root / "arrays" / "SECONDARY_TEST.npz"))
        z["subject_id"] = np.array([f"9{i // 3:07d}" for i in range(len(z["study_id"]))], dtype="U16")
        np.savez(root / "arrays" / "SECONDARY_TEST.npz", **z)
        F._LABEL_CACHE.clear()
        F.run(root, ("A", "B"), n_jobs=4)
        sealed_labels(root)
        T.B_REPS = 2000
        try:
            T.run(root)
            raise AssertionError("ran without addendum")
        except PermissionError as e:
            print("  ok   refused without addendum:", str(e)[:60])
        import r1_common
        add = {"protocol_locked_commit": "deadbeef", "osf_addendum_url": "https://osf.io/test",
               "sha256": {n: sha256_file(root / "fit12" / n) for n in T.DECISION_FILES},
               "test_inputs_sha256": {n: sha256_file(root / "arrays" / n) for n in T.TEST_INPUTS},
               "code_sha256": {"r1_locked_test.py": sha256_file(Path(T.__file__)),
                               "r1_fit_calibrate.py": sha256_file(Path(F.__file__)),
                               "r1_common.py": sha256_file(Path(r1_common.__file__))}}
        bad = dict(add, code_sha256=dict(add["code_sha256"], **{"r1_locked_test.py": "0" * 64}))
        json.dump(bad, open(root / "osf_addendum.json", "w"))
        try:
            T.run(root, fetch=fake_osf(bad))
            raise AssertionError("ran with unregistered code")
        except RuntimeError as e:
            print("  ok   refused unregistered code:", str(e)[:60])
        json.dump(add, open(root / "osf_addendum.json", "w"))
        try:
            T.run(root, fetch=fake_osf(add, state="in_progress"))
            raise AssertionError("ran with an unapproved OSF update")
        except PermissionError as e:
            print("  ok   refused unapproved OSF update:", str(e)[:50])
        try:
            T.run(root, fetch=fake_osf(add, drop=add["sha256"]["bundle.joblib"]))
            raise AssertionError("ran although OSF lacks the bundle hash")
        except PermissionError as e:
            print("  ok   refused OSF update missing a hash:", str(e)[:50])
        OSF = fake_osf(add)
        # a swapped test input is refused
        arr = root / "arrays" / "SECONDARY_TEST_dense.npy"
        keep_bytes = arr.read_bytes()
        np.save(arr, np.load(arr) + 1e-3)
        try:
            T.run(root, fetch=OSF)
            raise AssertionError("ran on an unpinned test input")
        except RuntimeError as e:
            print("  ok   refused changed test input:", str(e)[:60])
        arr.write_bytes(keep_bytes)
        # crash after the labels were opened: a reason-less rerun must be refused
        real = T.label_metrics
        def boom(*a, **k):
            raise MemoryError("simulated crash after unsealing")
        T.label_metrics = boom
        try:
            T.run(root, fetch=OSF)
        except MemoryError:
            pass
        T.label_metrics = real
        assert not (root / "fit13" / "results.json").exists()
        try:
            T.run(root, fetch=OSF)
            raise AssertionError("reason-less rerun allowed after a crash post-unseal")
        except PermissionError:
            print("  ok   crash after unsealing: reason-less rerun refused")
        shutil.rmtree(root / "fit13")          # reset for the rest of the self-test
        t0 = time.time()
        res = T.run(root, fetch=OSF)
        print(f"  ok   locked test ran in {time.time() - t0:.0f}s")
        rec = json.loads((root / "fit13" / "pre_unseal_record.json").read_text())
        assert len(rec["files"]) == 4
        for bb in ("A", "B"):
            for role in ("PRIMARY_TEST", "SECONDARY_TEST"):
                r = res["backbones"][bb][role]
                h = r["hypotheses"]
                assert len(h["H1"]) == 3 and len(h["H3"]) == 5 and "p_holm" in h["H3"][0]
                ug = r["rules"][f"K_primary|UGATE|ltt|{res['targets']['alphas']['K_primary'][0]}"]
                lo, hi = ug["referral_ci"]
                assert lo <= ug["referral"] <= hi
                assert any(k.split("|")[1] == "ORACLE" for k in r["rules"])
                print(f"  ok   {bb}/{role}: n={r['n']} patients={r['patients']}  H2 {h['H2']['diff_per_1000']:+.1f}"
                      f" [{h['H2']['ci95'][0]:+.1f},{h['H2']['ci95'][1]:+.1f}]  H3 p_holm="
                      + ",".join(f"{x['comparator']}:{x['p_holm']:.2f}" for x in h["H3"])
                      + f"  calib {r['calibrator_attainment']}  subgroups {len(r.get('subgroups', {}))}"
                      + (f"  radiologist kappa n={len(r['radiologist_labels']['kappa'])}" if 'radiologist_labels' in r else ""))
        for bb in ("A", "B"):
            r = res["backbones"][bb]["PRIMARY_TEST"]
            print(f"  info {bb} PRIMARY_TEST H1 (exchangeable synthetic test): " +
                  ", ".join(f"a={x['alpha']} risk={x['risk']:.4f}" for x in r["hypotheses"]["H1"]))
            assert all(x["point_meets"] for x in r["hypotheses"]["H1"]), f"U-gate missed a target ({bb})"
            c = r["calibrator_attainment"]
            print(f"  info {bb} attainment by calibrator: {c}")
            assert c["ltt"]["met"] / c["ltt"]["cells"] >= 0.9, c
        print("  ok   LTT attains its targets on exchangeable synthetic test data")
        # clustered CI should be wider than iid for the same data: check SECONDARY has fewer patients than studies
        assert res["backbones"]["A"]["SECONDARY_TEST"]["patients"] < res["backbones"]["A"]["SECONDARY_TEST"]["n"]
        try:
            T.run(root, fetch=OSF)
            raise AssertionError("second evaluation allowed without a reason")
        except PermissionError:
            print("  ok   second evaluation refused without a reason")
        T.run(root, fetch=OSF, reason="selftest rerun")
        assert list((root / "fit13").glob("results_before_*.json")), "first result not kept"
        print("  ok   rerun with reason keeps the first result")
        # tampering with the decisions after recording is caught
        d = root / "fit13" / "decisions_A_PRIMARY_TEST.npz"
        zz = dict(np.load(d))
        zz["answered"] = ~zz["answered"]
        np.savez_compressed(d, **zz)
        try:
            T.run(root, fetch=OSF, reason="tamper")
            raise AssertionError("tampered decisions accepted")
        except RuntimeError:
            print("  ok   altered decisions refused")
        print("ALL STEP-13 SELF-TESTS PASSED")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
