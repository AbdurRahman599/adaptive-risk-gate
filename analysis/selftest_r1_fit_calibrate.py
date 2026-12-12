"""Self-test for step 12 (r1_fit_calibrate). Synthetic data only; no patient data is read.

Part 1  statistical validity of the calibration code: P(true risk of the selected cutoff > alpha) <= delta
        for LTT, on a continuous score and on a heavily tied score (tie-key rule), with a known risk curve.
        Naive thresholding must visibly fail the same check (shows the test has power).
Part 2  end-to-end run on synthetic arrays with the real feature sizes: ordering guards, test-role refusal,
        frozen targets, bundle reload, apply_rules reproduces the calibration-set referral.

    python selftest_r1_fit_calibrate.py [--reps 1000] [--quick]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import r1_fit_calibrate as R  # noqa: E402
from r1_common import LABELS  # noqa: E402


# ----------------------------------------------------------------------------- part 1
def true_risk_continuous(ts, tk):
    """score s ~ U(0,1), loss ~ Bernoulli(0.3 s^2): R(t) = 0.1 t^3 for answering s < t."""
    t = np.clip(ts, 0, 1)
    return 0.1 * t ** 3


def true_risk_tied(ts, tk, levels):
    """s uniform on `levels`, loss ~ Bernoulli(0.3 s^2), tie key U(0,1) independent."""
    g = 0.3 * levels ** 2
    pr = 1 / len(levels)
    below = (levels < ts)
    r = (g * below).sum() * pr
    if np.isfinite(ts) and np.any(levels == ts):
        r += pr * 0.3 * ts ** 2 * np.clip(tk, 0, 1)
    if ts == np.inf:
        r = (g * pr).sum()
    return float(r)


def validity(reps, n_cal=5000, n_gf=5000, alpha=0.02, seed=1):
    rng = np.random.default_rng(seed)
    levels = np.linspace(0, 1, 11)
    out = {}
    for kind in ("continuous", "tied"):
        draw = (lambda n: rng.uniform(0, 1, n)) if kind == "continuous" else (lambda n: rng.choice(levels, n))
        risk = (lambda ts, tk: true_risk_continuous(ts, tk)) if kind == "continuous" else \
            (lambda ts, tk: true_risk_tied(ts, tk, levels))
        ts, tk = R.make_grid(draw(n_gf), rng.uniform(0, 1, n_gf))
        viol = {c: 0 for c in R.CALIBRATORS}
        ans = {c: [] for c in R.CALIBRATORS}
        mean_risk = {c: [] for c in R.CALIBRATORS}
        for _ in range(reps):
            s, k = draw(n_cal), rng.uniform(0, 1, n_cal)
            loss = (rng.uniform(0, 1, n_cal) < 0.3 * s ** 2).astype(float)
            A = R.answered(s, k, ts, tk)
            L = loss[:, None] * A
            for c, fn in R.CALIBRATE.items():
                g = fn(L, alpha)
                r = risk(ts[g], tk[g])
                viol[c] += r > alpha
                ans[c].append(A[:, g].mean())
                mean_risk[c].append(r)
        out[kind] = {c: {"P(risk>alpha)": viol[c] / reps, "mean_true_risk": float(np.mean(mean_risk[c])),
                         "answer_frac": float(np.mean(ans[c]))} for c in R.CALIBRATORS}
    return out


# ----------------------------------------------------------------------------- part 2
def make_synthetic_root(root: Path, sizes: dict, seed=7, sealed=False):
    rng = np.random.default_rng(seed)
    (root / "arrays").mkdir(parents=True)
    (root / "labels").mkdir()
    W = rng.normal(0, 1, (16, len(LABELS)))
    b = np.array([-0.4] + [-1.5] * (len(LABELS) - 1))
    Pi, Pt, Pd = rng.normal(0, 1, (16, 512)), rng.normal(0, 1, (16, 768)), rng.normal(0, 1, (16, 1024))
    rows, sealed_rows = [], []
    sid = 10_000_000
    for role, n in sizes.items():
        z = rng.normal(0, 1, (n, 16))
        y = (rng.uniform(0, 1, (n, len(LABELS))) < 1 / (1 + np.exp(-(z @ W / 3 + b)))).astype(int)
        present = rng.uniform(0, 1, n) < 0.8
        bio = (z @ Pi / 4 + rng.normal(0, 1, (n, 512))).astype(np.float32)
        text = np.where(present[:, None], z @ Pt / 4 + rng.normal(0, 1, (n, 768)), 0).astype(np.float32)
        dense = (z @ Pd / 4 + rng.normal(0, 1, (n, 1024))).astype(np.float32)
        study = np.array([str(sid + i) for i in range(n)], dtype="U16")
        sid += n
        np.savez(root / "arrays" / f"{role}.npz", subject_id=np.array([s[:7] + "9" for s in study], dtype="U16"),
                 study_id=study, dicom_id=np.array([f"d{s}" for s in study], dtype="U64"),
                 view=np.array(["PA"] * n, dtype="U4"), bio=bio, text=text, present=present,
                 tokens=np.full(n, 40))
        np.save(root / "arrays" / f"{role}_dense.npy", dense)
        test = role in ("PRIMARY_TEST", "SECONDARY_TEST")
        if test and not sealed:
            continue
        for i in range(n):
            vals = []
            for j in range(len(LABELS)):
                u = rng.uniform()
                vals.append("-1.0" if u < 0.03 else ("" if (u < 0.5 and y[i, j] == 0) else f"{float(y[i, j]):.1f}"))
            if rng.uniform() < 0.01:
                continue   # a study with no label row
            (sealed_rows if test else rows).append(["chexpert", study[i][:7] + "9", study[i]] + vals)
            if test:
                sealed_rows.append(["negbio", study[i][:7] + "9", study[i]] + vals)
                if role == "SECONDARY_TEST" and i % 2:
                    sealed_rows.append(["radiologist_report", study[i][:7] + "9", study[i]] + vals)
    with gzip.open(root / "labels" / "labels_dev_PRIVATE.csv.gz", "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "subject_id", "study_id"] + LABELS)
        w.writerows(rows)
    if sealed:
        with gzip.open(root / "labels" / "labels_SEALED_TEST_PRIVATE.csv.gz", "wt", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["source", "subject_id", "study_id"] + LABELS)
            w.writerows(sealed_rows)


def expect_refusal(fn, what):
    try:
        fn()
    except PermissionError as e:
        print(f"  ok   refused: {what} ({str(e)[:70]}...)")
        return
    raise AssertionError(f"NOT refused: {what}")


def end_to_end(quick: bool):
    import joblib
    sizes = {"FIT": 2500, "TUNE": 700, "GATE_FIT": 2000, "CALIBRATION": 2000, "PRIMARY_TEST": 600} if quick else \
        {"FIT": 6000, "TUNE": 1500, "GATE_FIT": 5000, "CALIBRATION": 5000, "PRIMARY_TEST": 2000}
    root = Path(tempfile.mkdtemp(prefix="r1_selftest_"))
    try:
        make_synthetic_root(root, sizes)
        R._LABEL_CACHE.clear()
        expect_refusal(lambda: R.read_dev_labels(root, "PRIMARY_TEST", ["1"]), "test-role labels")
        expect_refusal(lambda: R.read_dev_labels(root, "CALIBRATION", ["1"]), "CALIBRATION labels before targets.json")
        t0 = time.time()
        man = R.run(root, ("A", "B"), n_jobs=4)
        print(f"  ok   pipeline ran in {time.time() - t0:.0f}s; files: {sorted(man['sha256'])}")
        # rerun of freeze_targets must accept identical, refuse changed
        tj = (root / "fit12" / "targets.json").read_text()
        import json
        r0 = {k: float(v) for k, v in json.loads(tj)["r0"].items()}
        R.freeze_targets(root / "fit12", r0)
        try:
            R.freeze_targets(root / "fit12", {k: v + 0.01 for k, v in r0.items()})
            raise AssertionError("changed targets were accepted")
        except RuntimeError:
            print("  ok   changed targets refused")
        # bundle reload + apply_rules reproduces the calibration report on CALIBRATION
        B = joblib.load(root / "fit12" / "bundle.joblib")
        rep = json.loads((root / "fit12" / "calibration_report.json").read_text())
        for bb in ("A", "B"):
            mdl = B["models"][bb]
            cal = R.load_features(root, "CALIBRATION", bb)
            y, m = R.read_dev_labels(root, "CALIBRATION", cal["study"])
            lc = R.losses(R.predict(mdl, cal)[0], y, m)
            ans = R.apply_rules(mdl, cal, lc)
            n_checked = 0
            for r in rep[bb]:
                if r["calibrator"] == "fixed_tune":
                    key = f"{r['task']}|{r['method']}|fixed_tune|None"
                else:
                    key = f"{r['task']}|{r['method']}|{r['calibrator']}|{r['alpha']}"
                a = ans[key]
                assert abs((1 - a.mean()) - r["cal_referral"]) < 1e-12, (bb, key)
                assert abs((lc[r["task"]] * a).mean() - r["cal_risk"]) < 1e-12, (bb, key)
                n_checked += 1
            prim = [r for r in rep[bb] if r["task"] == "K_primary" and r["calibrator"] == "ltt"
                    and r["method"] in ("UGATE", "ABN", "MSP", "AMB")]
            print(f"  ok   Backbone {bb}: apply_rules reproduces {n_checked} calibration-report rows; "
                  "K_primary LTT referral: " + ", ".join(f"{r['method']}@{r['alpha']}={r['cal_referral']:.3f}"
                                                         for r in prim))
            a1 = json.loads(tj)["alphas"]["K_primary"][0]
            lttp = {r["method"]: r["cal_referral"] for r in rep[bb] if r["task"] == "K_primary" and r["alpha"] == a1
                    and r["calibrator"] in ("ltt", "clopper_pearson_npv")}
            print(f"  info Backbone {bb} referral at alpha1={a1}: " + ", ".join(f"{k}={v:.3f}" for k, v in lttp.items()))
            assert set(lttp) == set(R.METHODS), sorted(lttp)
            cp = [r for r in rep[bb] if r["method"] == "CTRI_PUBLISHED" and r["task"] == "K_primary"]
            print(f"  info Backbone {bb} CTRI as published (own conditional target, synthetic prevalence "
                  f"{float(lc['Y_primary'].mean()):.2f}): " + ", ".join(f"{r['alpha']}->{r['cal_referral']:.3f}" for r in cp))
            bad = {k: v for k, v in lttp.items() if v >= 0.99}
            assert not bad, f"methods referring (almost) everyone: {bad}"
            eq = [r for r in rep[bb] if r["method"].startswith("UGATE_eqrisk")]
            assert {r["calibrator"] for r in eq} == {"naive", "ltt"}
            test = R.load_features(root, "PRIMARY_TEST", bb)
            at = R.apply_rules(mdl, test)
            assert all(len(v) == len(test["study"]) for v in at.values())
            assert not any("ORACLE" in k for k in at)
        print("  ok   test role scored label-free (ORACLE skipped without labels)")
        tg = json.loads(tj)
        print(f"  info targets: r0={tg['r0']}  alphas={tg['alphas']}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    print("Part 1: calibration validity, alpha=0.02, delta=0.10")
    res = validity(a.reps)
    for kind, d in res.items():
        for c, v in d.items():
            print(f"  {kind:10s} {c:5s} P(true risk>alpha)={v['P(risk>alpha)']:.3f}  "
                  f"mean true risk={v['mean_true_risk']:.4f}  answered={v['answer_frac']:.3f}")
        assert d["ltt"]["P(risk>alpha)"] <= R.DELTA, f"LTT violates delta on {kind} scores"
        assert d["crc"]["mean_true_risk"] <= 0.02 + 1e-3, f"CRC exceeds alpha in expectation on {kind} scores"
        assert d["naive"]["P(risk>alpha)"] > 0.2, f"naive check has no power on {kind} scores"
    print("  ok   LTT within delta on continuous and tied scores; naive fails as expected")
    rng = np.random.default_rng(0)
    f = rng.beta(1.2, 3, 5000)
    yc = (rng.uniform(0, 1, 5000) < 0.9 * f).astype(float)
    lam = R.ctri_published(f, yc, 0.10)
    rel = f <= lam
    assert lam is not None and 0.2 < rel.mean() < 0.9 and yc[rel].mean() <= 0.10, (lam, rel.mean())
    print(f"  ok   CTRI as published releases {rel.mean():.3f} at conditional target 0.10 "
          f"(prevalence {yc.mean():.2f}, realised {yc[rel].mean():.3f})")
    print("Part 2: end-to-end synthetic run")
    end_to_end(a.quick)
    print("ALL SELF-TESTS PASSED")
