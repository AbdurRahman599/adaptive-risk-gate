"""Step 13 of protocol ARG-JMI-R1: the locked test (Sections 10, 11, 13, 14).

Three phases, in this order, each refusing to run out of order:

  lock_check   osf_addendum.json must exist (registered pre-test addendum) and its hashes must match fit12/
  decide       every frozen rule is applied to PRIMARY_TEST and SECONDARY_TEST WITHOUT labels; the ANSWER/REFER
               decisions are saved and hashed (fit13/decisions_*.npz, pre_unseal_record.json)
  evaluate     only then are the sealed labels opened (r1_common.open_sealed_labels); endpoints, bootstrap,
               hypotheses H1-H3, secondary and label-sensitivity analyses -> fit13/results.json + tables

The primary test is scored once (Section 14.2). A second evaluate refuses unless a reason is given; both runs are kept.

    python r1_locked_test.py --root <arg_r1 working copy> [--reason "..."]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import numpy as np

import r1_fit_calibrate as F
from r1_common import LABELS, PROTOCOL_ID, TEST_ROLES, UNSEAL_PHRASE, json_write, open_sealed_labels, sha256_file

B_REPS = 10_000
SEED = 20261208
AGE_BANDS = ((0, 40, "<40"), (40, 65, "40-64"), (65, 200, ">=65"))
MIN_SUBGROUP = 100
H3_COMPARATORS = ("MSP", "ENT", "AMB", "CTRI", "MSL2D")
DECISION_FILES = ("targets.json", "thresholds.json", "calibration_report.json", "bundle.joblib")
TEST_INPUTS = ("PRIMARY_TEST.npz", "PRIMARY_TEST_dense.npy", "SECONDARY_TEST.npz", "SECONDARY_TEST_dense.npy")
CONFIRMATORY = ("A", "PRIMARY_TEST")
log = F.log


# ----------------------------------------------------------------------------- phase 1: lock
OSF_REGISTRATION = "j54k8"


def _osf_get(url: str) -> dict:
    import urllib.request
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.api+json", "User-Agent": "arg-r1-lock-check"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def verify_osf(a: dict, fetch=_osf_get) -> dict:
    """The addendum must be registered, approved and public on OSF, and must contain every pinned hash."""
    reg = fetch(f"https://api.osf.io/v2/registrations/{OSF_REGISTRATION}/")
    href = reg["data"]["relationships"]["latest_response"]["links"]["related"]["href"]
    resp = fetch(href)["data"]["attributes"]
    if resp.get("reviews_state") != "approved":
        raise PermissionError(f"The latest OSF registration update is '{resp.get('reviews_state')}', not approved.")
    text = json.dumps(resp.get("revision_responses", {}))
    needed = list(a["sha256"].values()) + list(a["code_sha256"].values()) + list(a["test_inputs_sha256"].values())
    missing = [h[:12] for h in needed if h not in text]
    if missing:
        raise PermissionError(f"The approved OSF update does not contain these pinned hashes: {missing}")
    if a["protocol_locked_commit"] not in text:
        raise PermissionError("The approved OSF update does not name the protocol-locked commit.")
    return {"date_submitted": resp.get("date_submitted"), "reviews_state": resp.get("reviews_state")}


def lock_check(root: Path, fetch=_osf_get) -> dict:
    root = Path(root)
    add = root / "osf_addendum.json"
    if not add.exists():
        raise PermissionError("osf_addendum.json missing: the pre-test OSF addendum must be registered first.")
    a = json.loads(add.read_text())
    for k in ("protocol_locked_commit", "osf_addendum_url", "sha256", "code_sha256"):
        if not a.get(k):
            raise PermissionError(f"osf_addendum.json lacks '{k}'.")
    import r1_common
    running = {"r1_locked_test.py": sha256_file(Path(__file__)), "r1_fit_calibrate.py": sha256_file(Path(F.__file__)),
               "r1_common.py": sha256_file(Path(r1_common.__file__))}
    for name, got in running.items():
        if a["code_sha256"].get(name) != got:
            raise RuntimeError(f"{name} ({got[:12]}) is not the code registered in the addendum.")
    for name in DECISION_FILES:
        got = sha256_file(root / "fit12" / name)
        if got != a["sha256"].get(name):
            raise RuntimeError(f"fit12/{name} hash {got[:12]} differs from the registered addendum.")
    man = json.loads((root / "fit12" / "fit12_manifest.json").read_text())
    if man["code_sha256"] != running["r1_fit_calibrate.py"]:
        raise RuntimeError("r1_fit_calibrate.py differs from the code that produced fit12 (fit12_manifest).")
    import sklearn
    if sklearn.__version__ != man["versions"]["sklearn"]:
        raise RuntimeError(f"scikit-learn {sklearn.__version__} differs from fit12 ({man['versions']['sklearn']}); "
                           "install that exact version before loading the bundle.")
    if np.__version__.split(".")[:2] != man["versions"]["numpy"].split(".")[:2]:
        raise RuntimeError(f"numpy {np.__version__} differs from fit12 ({man['versions']['numpy']}).")
    for name, h in a.get("test_inputs_sha256", {}).items():
        got = sha256_file(root / "arrays" / name)
        if got != h:
            raise RuntimeError(f"arrays/{name} ({got[:12]}) is not the test input pinned in the addendum.")
    if set(a.get("test_inputs_sha256", {})) != set(TEST_INPUTS):
        raise PermissionError("osf_addendum.json must pin all test input files: " + ", ".join(TEST_INPUTS))
    a["osf_verified"] = verify_osf(a, fetch)
    log("OSF addendum verified online:", a["osf_verified"])
    log("lock verified:", a["osf_addendum_url"], "commit", a["protocol_locked_commit"][:10])
    return a


# ----------------------------------------------------------------------------- phase 2: decide (no labels)
def decide(root: Path, bundle) -> dict:
    out = Path(root) / "fit13"
    out.mkdir(exist_ok=True)
    rec_path = out / "pre_unseal_record.json"
    record = {"protocol": PROTOCOL_ID, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {}}
    for bb, model in bundle["models"].items():
        for role in TEST_ROLES:
            feats = F.load_features(root, role, bb)
            ans = F.apply_rules(model, feats)              # no loss argument: ORACLE is skipped
            names = sorted(ans)
            target = out / f"decisions_{bb}_{role}.npz"
            mat = np.stack([ans[n] for n in names]).astype(bool)
            if target.exists():
                with np.load(target, allow_pickle=False) as z:
                    same = list(z["names"]) == names and np.array_equal(z["answered"], mat) and \
                        np.array_equal(z["study_id"], feats["study"])
                if not same:
                    raise RuntimeError(f"{target.name} exists and differs from a fresh application of the rules.")
            else:
                np.savez_compressed(target, names=np.array(names), answered=mat, study_id=feats["study"],
                                    subject_id=feats["subject"])
            record["files"][target.name] = {"sha256": sha256_file(target), "n": int(mat.shape[1]),
                                            "rules": len(names)}
            log(f"decisions {bb}/{role}: {mat.shape[1]} patients x {len(names)} rules")
    if rec_path.exists():
        old = json.loads(rec_path.read_text())
        if old["files"] != record["files"]:
            raise RuntimeError("pre_unseal_record.json differs from the current decisions.")
        return old
    json_write(rec_path, record)
    return record


# ----------------------------------------------------------------------------- labels
def read_sealed(root: Path, study_ids, source: str):
    path = open_sealed_labels(Path(root), UNSEAL_PHRASE)
    rows = {}
    with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["source"] == source:
                rows[r["study_id"]] = r
    y = np.zeros((len(study_ids), len(LABELS)), np.float32)
    m = np.zeros_like(y)
    for i, st in enumerate(study_ids):
        r = rows.get(str(st))
        if r is None:
            continue
        for j, lab in enumerate(LABELS):
            v = r[lab].strip()
            val = float(v) if v else 0.0
            if val == -1.0:
                continue
            m[i, j] = 1.0
            y[i, j] = float(val == 1.0)
    has = np.array([str(s) in rows for s in study_ids])
    return y, m, has


# ----------------------------------------------------------------------------- bootstrap
def boot_weights(cluster, reps, seed):
    """Yields (chunk, n) weight matrices: patient-level iid when clusters are unique, cluster resampling otherwise."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(cluster, return_inverse=True)
    k = len(uniq)
    done = 0
    while done < reps:
        c = min(250, reps - done)
        draws = rng.integers(0, k, (c, k))
        cnt = np.zeros((c, k), np.float32)
        np.add.at(cnt, (np.repeat(np.arange(c), k), draws.ravel()), 1)
        yield cnt[:, inv]
        done += c


def boot_means(V, cluster, reps=B_REPS, seed=SEED):
    """V: (v, n) per-patient vectors -> (reps, v) bootstrap means (same resamples for every vector: paired)."""
    out = []
    for W in boot_weights(cluster, reps, seed):
        out.append((W @ V.T) / W.sum(1, keepdims=True))
    return np.concatenate(out)


# ----------------------------------------------------------------------------- endpoints
def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def two_sided_p(d):
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 2 / (len(d) + 1)))


def fp_fraction(p, y, m):
    fp = (y < .5) & (m > .5) & (p >= F.CUTOFF)
    return fp.sum(1) / np.maximum((m > .5).sum(1), 1)


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins)
                     if (idx == b).any()))


def label_metrics(p, y, m):
    from sklearn.metrics import average_precision_score, roc_auc_score
    out = {}
    for j, lab in enumerate(LABELS):
        k = m[:, j] > .5
        yy, pp = y[k, j], p[k, j]
        row = {"n": int(k.sum()), "positives": int(yy.sum())}
        if 0 < yy.sum() < len(yy):
            row.update(auroc=float(roc_auc_score(yy, pp)), auprc=float(average_precision_score(yy, pp)))
        if len(yy):
            row.update(brier=float(((pp - yy) ** 2).mean()), ece=ece(pp, yy))
        out[lab] = row
    return out


def kappa(a, b):
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def rule_table(names, A, L, cluster, alphas_of):
    """Point estimates and 95 % CIs of referral and risk for every rule (paired bootstrap)."""
    V = np.concatenate([1 - A, A * L[None, :] if L.ndim == 1 else A * L], 0).astype(np.float32)
    bm = boot_means(V, cluster)
    nr = len(names)
    tab = {}
    for i, n in enumerate(names):
        ref, risk = bm[:, i], bm[:, nr + i]
        a = A[i].astype(bool)
        tab[n] = {"referral": float(1 - a.mean()), "referral_ci": np.quantile(ref, [.025, .975]).tolist(),
                  "risk": float((A[i] * (L if L.ndim == 1 else L[i])).mean()),
                  "risk_ci": np.quantile(risk, [.025, .975]).tolist(),
                  "risk_upper95_one_sided": float(np.quantile(risk, .95)), "alpha": alphas_of(n)}
    return tab, bm


def parse_alpha(name):
    a = name.split("|")[3]
    return None if a == "None" else float(a)


def evaluate(root: Path, bundle, reason: str | None = None) -> dict:
    root = Path(root)
    out = root / "fit13"
    rec = json.loads((out / "pre_unseal_record.json").read_text())
    for fname, info in rec["files"].items():
        if sha256_file(out / fname) != info["sha256"]:
            raise RuntimeError(f"{fname} changed after it was recorded.")
    res_path = out / "results.json"
    unseal_log = out / "unseal_log.json"
    if (res_path.exists() or unseal_log.exists()) and not reason:
        raise PermissionError("Test labels were already opened (results.json or unseal_log.json exists). "
                              "A rerun needs --reason; all results are kept.")
    entries = json.loads(unseal_log.read_text()) if unseal_log.exists() else []
    entries.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "reason": reason,
                    "code_sha256": sha256_file(Path(__file__))})
    json_write(unseal_log, entries)          # written BEFORE the first sealed label is read
    targets = json.loads((root / "fit12" / "targets.json").read_text())
    a1 = targets["alphas"]["K_primary"][0]
    results = {"protocol": PROTOCOL_ID, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "reason": reason,
               "targets": targets, "pre_unseal_record": rec, "backbones": {}}
    demo = load_demographics(root)
    for bb, model in bundle["models"].items():
        results["backbones"][bb] = {}
        for role in TEST_ROLES:
            feats = F.load_features(root, role, bb)
            with np.load(out / f"decisions_{bb}_{role}.npz", allow_pickle=False) as z:
                names, A, sid = [str(x) for x in z["names"]], z["answered"].astype(np.float32), z["study_id"]
            assert np.array_equal(sid, feats["study"])
            y, m, has = read_sealed(root, feats["study"], "chexpert")
            p = F.predict(model, feats)[0]
            loss = F.losses(p, y, m)
            cluster = feats["subject"]
            # ORACLE rules need the loss; computed now and reported as reference only
            orc = {k: v for k, v in F.apply_rules(model, feats, loss).items() if "|ORACLE|" in k}
            names_all = names + sorted(orc)
            A_all = np.concatenate([A, np.stack([orc[k] for k in sorted(orc)]).astype(np.float32)]) if orc else A
            L_all = np.stack([loss[n.split("|")[0]] for n in names_all])
            tab, bm = rule_table(names_all, A_all, L_all, cluster, parse_alpha)
            r = {"n": len(p), "patients": int(len(np.unique(cluster))), "without_label_row": int((~has).sum()),
                 "answer_all_risk": {t: float(loss[t].mean()) for t in F.TASKS},
                 "rules": tab}
            # conditional risk among answered and FP fraction, per rule
            fpf = fp_fraction(p, y, m)
            for i, n in enumerate(names_all):
                a = A_all[i] > .5
                tab[n]["conditional_risk_answered"] = float(L_all[i][a].mean()) if a.any() else None
                tab[n]["fp_fraction_answered"] = float(fpf[a].mean()) if a.any() else None
                if n.split("|")[1] == "CTRI_PUBLISHED":   # its own endpoint: critical positives among released
                    yc = loss["Y_" + F.task_crit(n.split("|")[0])]
                    cp = float(yc[a].mean()) if a.any() else 0.0
                    tab[n]["conditional_critical_positive_released"] = cp
                    tab[n]["meets_own_target"] = cp <= float(n.split("|")[3])
            # hypotheses (paired, same resamples): referral difference per 1,000
            idx = {n: i for i, n in enumerate(names_all)}
            def key(meth, alpha=a1, cal="ltt"):
                return f"K_primary|{meth}|{cal}|{alpha}"
            hyp = {"H1": [], "H2": None, "H3": []}
            for alpha in targets["alphas"]["K_primary"]:
                t = tab[key("UGATE", alpha)]
                hyp["H1"].append({"alpha": alpha, "risk": t["risk"], "upper95": t["risk_upper95_one_sided"],
                                  "point_meets": t["risk"] <= alpha, "upper_meets": t["risk_upper95_one_sided"] <= alpha})
            u = idx[key("UGATE")]
            def diff(meth):
                c = idx[key(meth)]
                d = 1000 * (bm[:, u] - bm[:, c])
                point = 1000 * (tab[key("UGATE")]["referral"] - tab[key(meth)]["referral"])
                return point, d
            point, d = diff("ABN")
            hyp["H2"] = {"comparator": "ABN", "diff_per_1000": point, "ci95": np.quantile(d, [.025, .975]).tolist(),
                         "upper95_one_sided": float(np.quantile(d, .95)),
                         "success": bool(np.quantile(d, .95) < 0),
                         "risk_ugate": tab[key("UGATE")]["risk"], "risk_abn": tab[key("ABN")]["risk"]}
            ps = []
            for meth in H3_COMPARATORS:
                point, d = diff(meth)
                ps.append(two_sided_p(d))
                hyp["H3"].append({"comparator": meth, "diff_per_1000": point,
                                  "ci95": np.quantile(d, [.025, .975]).tolist(), "p": ps[-1],
                                  "risk_ugate": tab[key("UGATE")]["risk"], "risk_comparator": tab[key(meth)]["risk"]})
            for h, padj in zip(hyp["H3"], holm(ps)):
                h["p_holm"] = float(padj)
                h["success"] = bool(padj < 0.05 and h["diff_per_1000"] < 0)
            r["hypotheses"] = hyp
            # calibration-procedure comparison: cells meeting target (point estimate)
            cells = {}
            for n, t in tab.items():
                task, meth, cal, alpha = n.split("|")
                if cal in F.CALIBRATORS and alpha != "None" and meth != "ORACLE" and not meth.startswith("UGATE_eqrisk"):
                    c = cells.setdefault(cal, {"cells": 0, "met": 0})
                    c["cells"] += 1
                    c["met"] += int(t["risk"] <= float(alpha))
            r["calibrator_attainment"] = cells
            r["label_metrics"] = label_metrics(p, y, m)
            # NegBio label sensitivity (13.5): primary rules re-scored against NegBio labels
            yn, mn, _ = read_sealed(root, feats["study"], "negbio")
            ln = F.losses(p, yn, mn)
            r["negbio"] = {n: {"risk": float((A_all[i] * ln[n.split('|')[0]]).mean())}
                           for i, n in enumerate(names_all) if n.startswith("K_primary|") and "|ltt|" in n}
            # label quality (13.3): radiologist report labels where they exist (official test studies)
            yr, mr, hr = read_sealed(root, feats["study"], "radiologist_report")
            if hr.sum():
                kap = {}
                for j, lab in enumerate(LABELS):
                    k = hr & (m[:, j] > .5) & (mr[:, j] > .5)
                    if k.sum() >= 20:
                        kap[lab] = {"n": int(k.sum()), "kappa": kappa(y[k, j], yr[k, j])}
                lr = F.losses(p, yr, mr)
                r["radiologist_labels"] = {"studies": int(hr.sum()), "kappa": kap,
                                           "primary_rules": {n: {"risk_chexpert": float((A_all[i] * loss["K_primary"])[hr].mean()),
                                                                 "risk_radiologist": float((A_all[i] * lr["K_primary"])[hr].mean()),
                                                                 "referral": float(1 - A_all[i][hr].mean())}
                                                             for i, n in enumerate(names_all)
                                                             if n.startswith("K_primary|") and "|ltt|" in n}}
            # subgroups (13.4), descriptive, pooled thresholds
            if demo is not None:
                r["subgroups"] = subgroups(root, feats, demo, names_all, A_all, loss["K_primary"], targets)
            results["backbones"][bb][role] = r
            log(f"evaluated {bb}/{role}: H2 diff {hyp['H2']['diff_per_1000']:+.1f}/1000")
    if res_path.exists():
        res_path.rename(out / f"results_before_{time.strftime('%Y%m%d_%H%M%S')}.json")
    json_write(res_path, results)
    write_tables(out, results)
    return results


# ----------------------------------------------------------------------------- subgroups
def load_demographics(root: Path):
    for p in (Path(root) / "demographics" / "demographics_PRIVATE.csv",):
        if p.exists():
            with open(p, newline="", encoding="utf-8") as f:
                return {r["subject_id"]: r for r in csv.DictReader(f)}
    log("demographics file not found: subgroups skipped")
    return None


def study_years(root: Path, studies):
    meta = Path(root) / "meta" / "mimic-cxr-2.0.0-metadata.csv.gz"
    want, years = set(map(str, studies)), {}
    if not meta.exists():
        return years
    with gzip.open(meta, "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["study_id"] in want and r.get("StudyDate"):
                years[r["study_id"]] = int(r["StudyDate"][:4])
    return years


def subgroups(root, feats, demo, names, A, K, targets):
    years = study_years(root, feats["study"])
    sex = np.array([demo.get(s, {}).get("sex", "") or "Unknown" for s in feats["subject"]])
    race = np.array([demo.get(s, {}).get("race_group", "Unknown") for s in feats["subject"]])
    age = []
    for s, st in zip(feats["subject"], feats["study"]):
        d = demo.get(s, {})
        try:
            age.append(int(d["anchor_age"]) + years[str(st)] - int(d["anchor_year"]))
        except (KeyError, ValueError):
            age.append(-1)
    age = np.array(age)
    band = np.array([next((b for lo, hi, b in AGE_BANDS if lo <= a < hi), "Unknown") if a >= 0 else "Unknown"
                     for a in age])
    keep = [n for n in names if n.startswith("K_primary|") and "|ltt|" in n and n.split("|")[1] in ("UGATE", "ABN")]
    out = {}
    for var, vals in (("sex", sex), ("age_band", band), ("race_group", race)):
        for g in sorted(set(vals)):
            k = vals == g
            if g == "Unknown" or k.sum() < MIN_SUBGROUP:
                continue
            out[f"{var}={g}"] = {"n": int(k.sum()), "answer_all_risk": float(K[k].mean()),
                                 **{n: {"referral": float(1 - A[names.index(n)][k].mean()),
                                        "risk": float((A[names.index(n)] * K)[k].mean())} for n in keep}}
    return out


# ----------------------------------------------------------------------------- tables
def write_tables(out: Path, results):
    with open(out / "primary_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["backbone", "role", "task", "method", "calibrator", "alpha", "referral", "ref_lo", "ref_hi",
                    "risk", "risk_lo", "risk_hi", "risk_upper95", "meets_alpha"])
        for bb, roles in results["backbones"].items():
            for role, r in roles.items():
                for n, t in r["rules"].items():
                    task, meth, cal, alpha = n.split("|")
                    w.writerow([bb, role, task, meth, cal, alpha, round(t["referral"], 4), *np.round(t["referral_ci"], 4),
                                round(t["risk"], 5), *np.round(t["risk_ci"], 5), round(t["risk_upper95_one_sided"], 5),
                                "" if alpha == "None" or meth == "CTRI_PUBLISHED" else t["risk"] <= float(alpha)])
    hyp = {"confirmatory": "backbone A on PRIMARY_TEST (protocol Section 3); other rows are secondary (13.1) or the "
                           "official-test secondary cohort",
           **{bb: {role: r["hypotheses"] for role, r in roles.items()} for bb, roles in results["backbones"].items()}}
    json_write(out / "hypotheses.json", hyp)


def run(root, reason=None, fetch=_osf_get):
    import joblib
    root = Path(root)
    add = lock_check(root, fetch)
    bundle = joblib.load(root / "fit12" / "bundle.joblib")
    decide(root, bundle)
    res = evaluate(root, bundle, reason)
    json_write(root / "fit13" / "fit13_manifest.json",
               {"addendum": add["osf_addendum_url"], "osf_verified": add["osf_verified"],
                "code_sha256": sha256_file(Path(__file__)),
                "fit_code_sha256": sha256_file(Path(F.__file__)),
                "sha256": {p.name: sha256_file(p) for p in sorted((root / "fit13").glob("*")) if p.is_file()
                           and p.name != "fit13_manifest.json"}})
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--reason", default=None)
    a = ap.parse_args()
    run(a.root, a.reason)
