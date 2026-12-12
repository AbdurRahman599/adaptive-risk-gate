"""Step 12 of protocol ARG-JMI-R1: fit everything, freeze targets, calibrate thresholds (Sections 7-10).

Runs locally on the development roles only (FIT, TUNE, GATE_FIT, CALIBRATION). Test roles are refused.
Order is enforced in code:

  1. heads (FIT) -> C and temperatures (TUNE) -> conformal q and ABN operating points (TUNE)
  2. GATE_FIT predictions -> r0 -> targets.json written and hashed      (before any CALIBRATION label is read)
  3. gates, MS-L2D rejector, 201-point grids (GATE_FIT; rejector C on TUNE)
  4. CALIBRATION labels -> LTT (primary), CRC, naive; CTRI as published; equal-risk recalibration
  5. frozen bundle (bundle.joblib) + thresholds.json + manifest with hashes -> notebook 13 has no free parameter

    python r1_fit_calibrate.py --root D:/arg_r1_local [--backbones A B]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import platform
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.special import expit, logit, xlogy
from scipy.stats import beta, binom

from r1_common import LABELS, PROTOCOL_ID, TEST_ROLES, assert_not_sealed, json_write, labels_path_dev, sha256_file

# ----------------------------------------------------------------------------- frozen settings
SEED = 20261208
DEV_ROLES = ("FIT", "TUNE", "GATE_FIT", "CALIBRATION")
C_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)                    # 7.1 heads
MS_C_GRID = (1e-6, 3e-6, 1e-5, 3e-5) + C_GRID                           # 8 MS-L2D (extended downward)
T_GRID = np.geomspace(0.25, 8, 61)                                     # 7.1
MIN_TEMP_EACH = 30                                                     # 7.1 pooled temperature rule
MIN_OBS, MIN_CLASS = 20, 3                                             # 7.1 smoothed-prevalence rule
CUTOFF = 0.5                                                           # 7.1 hard prediction
CONF_ALPHA = 0.10                                                      # 8 AMB, Mondrian 90 %
RHO = 0.10                                                             # 9.3 simulated review residual
DELTA = 0.10                                                           # 9.1
N_GRID = 201                                                           # 9.1
CTRI_M = 5000                                                          # 8 CTRI (a) grid, as authors' code
CTRI_MIN_RELEASED = 500                                                # 8 CTRI (a) min_data for the NPV arm, authors' code
CTRI_NPV_ERR = (0.10, 0.075, 0.05, 0.04, 0.03)                         # 8 CTRI (a): 1 - desired NPV, authors' make_metrics.py
N_BAGS = 3                                                             # 8 U-gate
PCA_DIM = 32                                                           # 4SIG atypicality
TIE_SALT = "ARG-JMI-R1-tie:"                                           # 9.1 ties
ABN_SENS = (0.95, 0.99)                                                # 8 standard-practice points
BURDEN_TARGETS = (0.01, 0.02, 0.03, 0.04)                              # 10 secondary
CRITICAL_SETS = {                                                      # 10
    "primary": ("Pneumothorax", "Edema", "Pleural Effusion", "Consolidation", "Pneumonia"),
    "earlier4": ("Edema", "Consolidation", "Pneumonia", "Pneumothorax"),
    "ptx": ("Pneumothorax",),
}
# earlier author weights, sensitivity analysis only (Section 10); order = LABELS
AUTHOR_WEIGHTS = dict(zip(
    ["No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema",
     "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture",
     "Support Devices"],
    [0, .45, .45, .5, .65, .8, .7, .8, .4, 1, .6, .35, .5, .3]))
METHODS = ("UGATE", "ABN", "MSP", "ENT", "AMB", "CTRI", "MSL2D", "SIG4", "ORACLE")
CALIBRATORS = ("ltt", "crc", "naive")
EPS = 1e-6
NF = LABELS.index("No Finding")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def safe_prob(p):
    return np.clip(np.asarray(p, float), EPS, 1 - EPS)


def tie_key(study_ids) -> np.ndarray:
    """Label-blind uniform [0,1) secondary key, used only to break exact score ties (9.1)."""
    return np.array([int(hashlib.sha256(f"{TIE_SALT}{s}".encode()).hexdigest()[:13], 16) / 16 ** 13
                     for s in study_ids])


# ----------------------------------------------------------------------------- data
def load_features(root: Path, role: str, backbone: str) -> dict:
    """Label-free features of one role. Notebook 13 uses this for test roles too."""
    root = Path(root)
    with np.load(root / "arrays" / f"{role}.npz", allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    img = d["bio"] if backbone == "A" else np.load(root / "arrays" / f"{role}_dense.npy")
    assert len(img) == len(d["study_id"]), f"{role}: feature rows do not match ids"
    present = d["present"].astype(bool)
    text = np.where(present[:, None], d["text"], 0.0).astype(np.float32)
    return {"role": role, "study": d["study_id"].astype(str), "subject": d["subject_id"].astype(str),
            "view": d["view"].astype(str), "img": np.asarray(img, np.float32), "text": text, "present": present,
            "key": tie_key(d["study_id"].astype(str))}


_LABEL_CACHE: dict = {}


def read_dev_labels(root: Path, role: str, study_ids, source: str = "chexpert"):
    """(y, mask) from labels_dev. Refuses test roles, and CALIBRATION before targets.json exists (10)."""
    root = Path(root)
    if role in TEST_ROLES:
        raise PermissionError(f"{role} labels are sealed; only notebook 13 may open them.")
    if role == "CALIBRATION" and not (root / "fit12" / "targets.json").exists():
        raise PermissionError("CALIBRATION labels are read only after targets.json is frozen (Section 10).")
    path = labels_path_dev(root)
    assert_not_sealed(path)
    if (path, source) not in _LABEL_CACHE:
        rows = {}
        with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["source"] == source:
                    rows[r["study_id"]] = r
        _LABEL_CACHE[(path, source)] = rows
    rows = _LABEL_CACHE[(path, source)]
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
    return y, m


# ----------------------------------------------------------------------------- 7.1 heads
def _fit_label(z, yy, C):
    from sklearn.linear_model import LogisticRegression
    if len(yy) < MIN_OBS or min(yy.sum(), len(yy) - yy.sum()) < MIN_CLASS:
        return float((yy.sum() + 1) / (len(yy) + 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LogisticRegression(C=C, max_iter=1000).fit(z, yy)


class Heads:
    """One standardiser + one L2 logistic head (or smoothed prevalence) per finding, for one input type."""

    def __init__(self, C):
        self.C = C

    def fit(self, x, y, m, n_jobs=-1):
        from joblib import Parallel, delayed
        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler().fit(x)
        z = self.scaler.transform(x).astype(np.float32)
        self.models = Parallel(n_jobs=n_jobs)(
            delayed(_fit_label)(z[m[:, j] > .5], y[m[:, j] > .5, j], self.C) for j in range(y.shape[1]))
        return self

    def logits(self, x):
        z = self.scaler.transform(x)
        return np.column_stack([np.full(len(z), logit(m)) if isinstance(m, float) else m.decision_function(z)
                                for m in self.models])


def masked_logloss(p, y, m):
    p = safe_prob(p)
    ll = -(y * np.log(p) + (1 - y) * np.log1p(-p)) * m
    per = ll.sum(0) / np.maximum(m.sum(0), 1)
    return float(per[m.sum(0) > 0].mean())


def fit_temperature(lg, y, m):
    """Per finding from T_GRID by NLL; pooled temperature when either class has < 30 examples (7.1)."""
    def nll(z, yy):
        q = safe_prob(expit(z[:, None] / T_GRID))
        return -(yy[:, None] * np.log(q) + (1 - yy[:, None]) * np.log1p(-q)).mean(0)
    k = m > .5
    pooled = float(T_GRID[np.argmin(nll(lg[k], y[k]))]) if k.sum() > 50 else 1.0
    out = []
    for j in range(lg.shape[1]):
        kj = m[:, j] > .5
        yy = y[kj, j]
        out.append(pooled if min(yy.sum(), len(yy) - yy.sum()) < MIN_TEMP_EACH else
                   float(T_GRID[np.argmin(nll(lg[kj, j], yy))]))
    return np.array(out), pooled


def inputs(feats, kind):
    return feats["img"] if kind == "img" else np.concatenate([feats["img"], feats["text"]], 1)


def heads_fingerprint(fit, tune, kind, extra=""):
    import sklearn
    blob = json.dumps({"fit": fit["study"].tolist(), "tune": tune["study"].tolist(), "kind": kind,
                       "dim": int(inputs(fit, kind).shape[1]), "sklearn": sklearn.__version__, "extra": extra,
                       "rules": [MIN_OBS, MIN_CLASS]}, sort_keys=True).encode()
    return hashlib.sha256(blob + hashlib.sha256(inputs(fit, kind)[:256].tobytes()).digest()).hexdigest()[:16]


def fit_heads(fit, tune, yf, mf, yt, mt, n_jobs=-1, cache_dir=None, tag=""):
    """C by macro log-loss on TUNE, then temperatures on TUNE, per input type (7.1).
    With cache_dir, each fitted (input type, C) is saved so an interrupted session resumes."""
    import joblib
    out = {}
    for kind in ("img", "imgtxt"):
        rf = np.ones(len(yf), bool) if kind == "img" else fit["present"]
        rt = np.ones(len(yt), bool) if kind == "img" else tune["present"]
        xf, xt = inputs(fit, kind)[rf], inputs(tune, kind)[rt]
        fp = heads_fingerprint(fit, tune, kind, tag) if cache_dir else ""
        best = None
        for C in C_GRID:
            cpath = Path(cache_dir) / f"heads_{tag}_{kind}_{C:g}_{fp}.joblib" if cache_dir else None
            if cpath is not None and cpath.exists():
                h, loss = joblib.load(cpath)
                log(f"  heads {kind} C={C:g}: loaded from cache")
            else:
                h = Heads(C).fit(xf, yf[rf], mf[rf], n_jobs)
                loss = masked_logloss(expit(h.logits(xt)), yt[rt], mt[rt])
                if cpath is not None:
                    Path(cache_dir).mkdir(parents=True, exist_ok=True)
                    tmp = cpath.with_suffix(".tmp")
                    joblib.dump((h, loss), tmp)
                    tmp.replace(cpath)
            log(f"  heads {kind} C={C:g}: TUNE macro log-loss {loss:.5f}")
            if best is None or loss < best[0]:
                best = (loss, C, h)
        T, pooled = fit_temperature(best[2].logits(xt), yt[rt], mt[rt])
        out[kind] = {"heads": best[2], "C": best[1], "tune_logloss": best[0], "T": T, "T_pooled": pooled,
                     "n_fit": int(rf.sum()), "n_tune": int(rt.sum())}
        log(f"  heads {kind}: C={best[1]:g}, temperatures {np.round(T, 2).tolist()}")
    return out


def predict(model, feats):
    """Calibrated probabilities; image+history head when history is present, image-only otherwise (7.1)."""
    hi = model["heads"]["img"]
    p_img = safe_prob(expit(hi["heads"].logits(inputs(feats, "img")) / hi["T"]))
    p = p_img.copy()
    p_ctx = np.full_like(p, np.nan)
    pr = feats["present"]
    if pr.any():
        hc = model["heads"]["imgtxt"]
        p_ctx[pr] = safe_prob(expit(hc["heads"].logits(inputs(feats, "imgtxt")[pr]) / hc["T"]))
        p[pr] = p_ctx[pr]
    return p, p_img, p_ctx


# ----------------------------------------------------------------------------- losses (10)
def losses(p, y, m) -> dict:
    fn = (y > .5) & (m > .5) & (p < CUTOFF)
    pos = (y > .5) & (m > .5)
    out = {}
    for name, labs in CRITICAL_SETS.items():
        idx = [LABELS.index(l) for l in labs]
        out[f"K_{name}"] = fn[:, idx].any(1).astype(float)
        out[f"Y_{name}"] = pos[:, idx].any(1).astype(float)
    w_uni = np.array([0.0 if l == "No Finding" else 1.0 for l in LABELS])
    w_aut = np.array([AUTHOR_WEIGHTS[l] for l in LABELS])
    out["B_uniform"] = (fn * w_uni).sum(1) / w_uni.sum()
    out["B_author"] = (fn * w_aut).sum(1) / w_aut.sum()
    return out


TASKS = ("K_primary", "K_earlier4", "K_ptx", "B_uniform", "B_author")


def task_crit(task):
    return task.split("_", 1)[1] if task.startswith("K_") else "primary"


# ----------------------------------------------------------------------------- scores (8)
def conformal_q(p, y, m, alpha=CONF_ALPHA):
    q = np.ones((p.shape[1], 2))
    for j in range(p.shape[1]):
        for cls in (0, 1):
            k = (m[:, j] > .5) & (y[:, j] == cls)
            s = p[k, j] if cls == 0 else 1 - p[k, j]
            n = int(k.sum())
            rank = int(np.ceil((n + 1) * (1 - alpha)))
            if n and rank <= n:
                q[j, cls] = np.sort(s)[rank - 1]
    return q


def entropy(p):
    return -(p * np.log(p) + (1 - p) * np.log1p(-p))


def u_block(p, q):
    s = np.stack([p <= q[:, 0], (1 - p) <= q[:, 1]], -1)
    amb, empty = s.sum(2) == 2, s.sum(2) == 0
    return np.column_stack([p, entropy(p).mean(1), amb.mean(1), empty.mean(1), np.abs(p - .5).min(1)]), amb


def crit_prob(p, crit):
    idx = [LABELS.index(l) for l in CRITICAL_SETS[crit]]
    return 1 - np.prod(1 - p[:, idx], 1), idx


def sig4_block(model, feats, p, p_img, p_ctx, amb, crit):
    """4SIG ablation: U + disagreement (image-only vs image+history), missingness/atypicality, critical severity."""
    pr = feats["present"].astype(float)
    pc = np.where(np.isnan(p_ctx), p_img, p_ctx)
    mid = (p_img + pc) / 2
    kl = lambda a, b: a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))
    js = .5 * (kl(p_img, mid) + kl(pc, mid))
    D = np.column_stack([js.mean(1) * pr, js.max(1) * pr, ((p_img >= .5) != (pc >= .5)).mean(1) * pr, pr])
    a = model["atyp"]
    zi = a["img_scaler"].transform(feats["img"])
    ai = ((zi - a["img_pca"].inverse_transform(a["img_pca"].transform(zi))) ** 2).mean(1)
    zt = a["txt_scaler"].transform(feats["text"])
    at = ((zt - a["txt_pca"].inverse_transform(a["txt_pca"].transform(zt))) ** 2).mean(1) * pr
    M = np.column_stack([1 - pr, ai, at])
    f, idx = crit_prob(p, crit)
    pcr = p[:, idx]
    S = np.column_stack([f, pcr.max(1), (pcr * (pcr < .5)).sum(1), amb[:, idx].mean(1)])
    return np.concatenate([D, M, S], 1)


def ms_inputs(feats):
    return np.concatenate([feats["img"], feats["text"], feats["present"][:, None].astype(np.float32)], 1)


def ms_surrogate(r, loss, rho=RHO):
    """Mozannar-Sontag rejector-only surrogate with the classifier fixed (8): -(1-K)log s(-r) - (1-rho K)log s(r)."""
    return float(np.mean(-(1 - loss) * np.log(safe_prob(expit(-r))) - (1 - rho * loss) * np.log(safe_prob(expit(r)))))


def fit_ms(x_gf, loss_gf, x_tu, loss_tu):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(x_gf)
    z, zt = sc.transform(x_gf), sc.transform(x_tu)
    n = len(z)
    zz = np.concatenate([z, z])
    lab = np.r_[np.zeros(n), np.ones(n)]                       # 0 = answer, 1 = defer
    w = np.r_[1 - loss_gf, 1 - RHO * loss_gf]
    best = None
    for C in MS_C_GRID:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lr = LogisticRegression(C=C, max_iter=1000).fit(zz, lab, sample_weight=w)
        s = ms_surrogate(lr.decision_function(zt), loss_tu)
        if best is None or s < best[0]:
            best = (s, C, lr)
    return {"scaler": sc, "lr": best[2], "C": best[1], "tune_surrogate": best[0],
            "C_at_boundary": best[1] in (MS_C_GRID[0], MS_C_GRID[-1])}


def hgb_bag(x, target, seed=SEED):
    from sklearn.ensemble import HistGradientBoostingRegressor
    rng = np.random.default_rng(seed)
    bags = []
    for b in range(N_BAGS):
        i = rng.integers(0, len(x), len(x))
        bags.append(HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=7, min_samples_leaf=20,
                                                  l2_regularization=2.0, learning_rate=0.08,
                                                  random_state=seed + b).fit(x[i], target[i]))
    return bags


def bag_predict(bags, x):
    return np.mean([b.predict(x) for b in bags], 0)


def base_scores(model, feats):
    """Scores that need no label-trained gate. Returns (scores, p, U, extras)."""
    p, p_img, p_ctx = predict(model, feats)
    U, amb = u_block(p, model["q"])
    sc = {"ABN": 1 - p[:, NF],
          "MSP": np.minimum(p, 1 - p).max(1),
          "ENT": entropy(p).mean(1),
          "AMB": amb.mean(1)}
    for crit in CRITICAL_SETS:
        sc[f"CTRI_{crit}"] = crit_prob(p, crit)[0]
    return sc, p, U, {"p_img": p_img, "p_ctx": p_ctx, "amb": amb}


def task_scores(model, feats, task, base=None, loss=None):
    """All nine method scores for one task. ORACLE needs the true loss (reference only)."""
    sc, p, U, ex = base if base is not None else base_scores(model, feats)
    crit = task_crit(task)
    g = model["gates"][task]
    X4 = np.concatenate([U, sig4_block(model, feats, p, ex["p_img"], ex["p_ctx"], ex["amb"], crit)], 1)
    ms = g["ms"]
    out = {"UGATE": bag_predict(g["ugate"], U), "SIG4": bag_predict(g["sig4"], X4),
           "ABN": sc["ABN"], "MSP": sc["MSP"], "ENT": sc["ENT"], "AMB": sc["AMB"],
           "CTRI": sc[f"CTRI_{crit}"], "MSL2D": ms["lr"].decision_function(ms["scaler"].transform(ms_inputs(feats)))}
    if loss is not None:
        out["ORACLE"] = loss
    return out


# ----------------------------------------------------------------------------- 9 grid, rules, calibration
def make_grid(score, key, n_grid=N_GRID):
    """201 lexicographic (score, tie key) cutoffs from GATE_FIT quantiles; column 0 refers all, last answers all."""
    order = np.lexsort((key, score))
    s, k = score[order], key[order]
    n = len(s)
    pos = np.round((1 - np.linspace(1, 0, n_grid)) * n).astype(int)       # answered count on GATE_FIT
    ts = np.where(pos >= n, np.inf, s[np.minimum(pos, n - 1)])
    tk = np.where(pos >= n, np.inf, k[np.minimum(pos, n - 1)])
    ts[0], tk[0] = -np.inf, -np.inf
    return ts.astype(float), tk.astype(float)


def answered(score, key, ts, tk):
    """A_i(t) = 1 when (score, key) < (ts, tk) lexicographically. Broadcasts over grid columns."""
    s, k = np.asarray(score, float)[:, None], np.asarray(key, float)[:, None]
    return (s < ts) | ((s == ts) & (k < tk))


def hb_pvalue(risk_hat, n, alpha):
    """Hoeffding-Bentkus p-value for H0: risk > alpha, losses in [0,1] (Learn then Test)."""
    r = np.minimum(risk_hat, alpha)
    h1 = xlogy(r, r / alpha) + xlogy(1 - r, (1 - r) / (1 - alpha))
    return np.minimum(1.0, np.minimum(np.exp(-n * h1), np.e * binom.cdf(np.ceil(n * risk_hat - 1e-12), n, alpha)))


def ltt_index(L, alpha, delta=DELTA):
    ok = hb_pvalue(L.mean(0), L.shape[0], alpha) <= delta
    if not ok[0]:
        return 0
    bad = np.flatnonzero(~ok)
    return int(bad[0] - 1) if len(bad) else L.shape[1] - 1


def crc_index(L, alpha, B=1.0):
    ok = (L.sum(0) + B) / (L.shape[0] + 1) <= alpha
    if not ok[0]:
        return 0
    bad = np.flatnonzero(~ok)
    return int(bad[0] - 1) if len(bad) else L.shape[1] - 1


def naive_index(L, alpha):
    ok = np.flatnonzero(L.mean(0) <= alpha)
    return int(ok.max()) if len(ok) else 0


CALIBRATE = {"ltt": ltt_index, "crc": crc_index, "naive": naive_index}


def ctri_published(f, ycrit, alpha, delta=DELTA, m=CTRI_M, min_released=CTRI_MIN_RELEASED):
    """Conformal triage, NPV arm, following the authors' code (github.com/aangelopoulos/conformal-triage,
    ThresholdClassifier / ltt_calibration): release f <= lambda; lambdas releasing fewer than `min_released`
    calibration cases are dropped; scan from the fewest released upward and stop at the first lambda whose
    binomial upper bound (level 1 - delta, n = released count) of P(critical positive | released) exceeds alpha.
    Returns the last passing lambda, or None (refer all)."""
    lam_hat = None
    for lam in np.linspace(0, 1, m):
        rel = f <= lam
        n, x = int(rel.sum()), int(ycrit[rel].sum())
        if n < min_released:
            continue
        ucb = 1.0 if x == n else float(beta.ppf(1 - delta, x + 1, n - x))
        if ucb > alpha:
            break
        lam_hat = float(lam)
    return lam_hat


def abn_operating_point(score, key, abnormal, sens):
    """Lexicographic cutoff on TUNE: refer when (score, key) >= cutoff; sensitivity for 'abnormal' >= sens."""
    order = np.lexsort((key[abnormal], score[abnormal]))
    s, k = score[abnormal][order], key[abnormal][order]
    j = int(np.floor((1 - sens) * len(s)))
    return float(s[j]), float(k[j]), float(1 - j / len(s))


# ----------------------------------------------------------------------------- pipeline
def git_commit(path: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def freeze_targets(out: Path, r0: dict) -> dict:
    """targets.json written once; a rerun must reproduce it exactly (10)."""
    t = {"protocol": PROTOCOL_ID, "r0_source": "Backbone A answer-all critical-miss rate on GATE_FIT",
         "r0": {k: round(v, 6) for k, v in r0.items()}, "alphas": {}}
    for crit, r in r0.items():
        t["alphas"][f"K_{crit}"] = [max(round(0.5 * r, 3), 0.001), max(round(0.25 * r, 3), 0.001), 0.05]
    for b in ("B_uniform", "B_author"):
        t["alphas"][b] = list(BURDEN_TARGETS)
    path = out / "targets.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != t:
            raise RuntimeError("targets.json exists with different content; targets are frozen (Section 10).")
    else:
        json_write(path, t)
    log(f"targets frozen: {t['alphas']}  sha256 {sha256_file(path)[:16]}")
    return t


def fit_backbone(root: Path, bb: str, n_jobs=-1, cache_dir=None) -> tuple[dict, dict]:
    """Section 7 heads + TUNE quantities + GATE_FIT predictions and losses for one backbone."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    log(f"Backbone {bb}: loading FIT/TUNE/GATE_FIT")
    F = {r: load_features(root, r, bb) for r in ("FIT", "TUNE", "GATE_FIT")}
    yf, mf = read_dev_labels(root, "FIT", F["FIT"]["study"])
    keep = mf.sum(1) > 0
    fit = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in F["FIT"].items()}
    yf, mf = yf[keep], mf[keep]
    yt, mt = read_dev_labels(root, "TUNE", F["TUNE"]["study"])
    model = {"backbone": bb, "heads": fit_heads(fit, F["TUNE"], yf, mf, yt, mt, n_jobs, cache_dir, bb),
             "n": {"FIT": int(keep.sum()), "FIT_unlabelled_dropped": int((~keep).sum()),
                   "TUNE": len(yt), "GATE_FIT": len(F["GATE_FIT"]["study"])}}
    pt, _, _ = predict(model, F["TUNE"])
    model["q"] = conformal_q(pt, yt, mt)
    sc_img = StandardScaler().fit(fit["img"])
    tx = fit["text"][fit["present"]]
    sc_txt = StandardScaler().fit(tx)
    model["atyp"] = {"img_scaler": sc_img, "img_pca": PCA(PCA_DIM, random_state=SEED).fit(sc_img.transform(fit["img"])),
                     "txt_scaler": sc_txt, "txt_pca": PCA(PCA_DIM, random_state=SEED).fit(sc_txt.transform(tx))}
    # standard-practice ABN points on TUNE: abnormal = No Finding observed negative
    abnormal = (mt[:, NF] > .5) & (yt[:, NF] < .5)
    model["abn_points"] = {}
    for s in ABN_SENS:
        ts, tk, got = abn_operating_point(1 - pt[:, NF], F["TUNE"]["key"], abnormal, s)
        model["abn_points"][f"ABN{int(round(s * 100))}"] = {"ts": ts, "tk": tk, "tune_sensitivity": got,
                                                            "tune_abnormal_n": int(abnormal.sum())}
    yg, mg = read_dev_labels(root, "GATE_FIT", F["GATE_FIT"]["study"])
    pg, _, _ = predict(model, F["GATE_FIT"])
    return model, {"F": F, "yt": yt, "mt": mt, "pt": pt, "yg": yg, "mg": mg, "pg": pg}


def fit_gates(model, ctx):
    """U-gate, 4SIG, MS-L2D per task on GATE_FIT; MS C on TUNE; 201-point grids from GATE_FIT scores."""
    F = ctx["F"]
    lg = losses(ctx["pg"], ctx["yg"], ctx["mg"])
    lt = losses(ctx["pt"], ctx["yt"], ctx["mt"])
    base_g = base_scores(model, F["GATE_FIT"])
    sc, p, U, ex = base_g
    xg, xt = ms_inputs(F["GATE_FIT"]), ms_inputs(F["TUNE"])
    model["gates"], model["grids"] = {}, {}
    for task in TASKS:
        crit = task_crit(task)
        X4 = np.concatenate([U, sig4_block(model, F["GATE_FIT"], p, ex["p_img"], ex["p_ctx"], ex["amb"], crit)], 1)
        model["gates"][task] = {"ugate": hgb_bag(U, lg[task]), "sig4": hgb_bag(X4, lg[task]),
                                "ms": fit_ms(xg, lg[task], xt, lt[task])}
        s_all = task_scores(model, F["GATE_FIT"], task, base_g, lg[task])
        model["grids"][task] = {m: make_grid(s_all[m], F["GATE_FIT"]["key"]) for m in METHODS}
        log(f"  {task}: gates fitted (MS-L2D C={model['gates'][task]['ms']['C']:g}), grids built")
    return lg


def calibrate(model, root, targets):
    """Section 9 on CALIBRATION. Reads CALIBRATION labels (allowed only after targets.json)."""
    cal = load_features(root, "CALIBRATION", model["backbone"])
    y, m = read_dev_labels(root, "CALIBRATION", cal["study"])
    pc = predict(model, cal)[0]
    lc = losses(pc, y, m)
    base = base_scores(model, cal)
    rules, report = [], []
    for task in TASKS:
        s_all = task_scores(model, cal, task, base, lc[task])
        for meth in METHODS:
            ts, tk = model["grids"][task][meth]
            A = answered(s_all[meth], cal["key"], ts, tk)
            L = lc[task][:, None] * A
            for alpha in targets["alphas"][task]:
                for cname, fn in CALIBRATE.items():
                    g = fn(L, alpha)
                    rules.append({"task": task, "method": meth, "calibrator": cname, "alpha": alpha,
                                  "index": g, "ts": float(ts[g]), "tk": float(tk[g])})
                    report.append({**{k: rules[-1][k] for k in ("task", "method", "calibrator", "alpha", "index")},
                                   "cal_referral": float(1 - A[:, g].mean()), "cal_risk": float(L[:, g].mean())})
        if task.startswith("K_"):   # CTRI as published (its own conditional endpoint)
            crit = task_crit(task)
            for alpha in CTRI_NPV_ERR:   # its own endpoint and targets (conditional), not the population alphas
                lam = ctri_published(base[0][f"CTRI_{crit}"], lc[f"Y_{crit}"], alpha)
                rel = base[0][f"CTRI_{crit}"] <= (lam if lam is not None else -1)
                rules.append({"task": task, "method": "CTRI_PUBLISHED", "calibrator": "clopper_pearson_npv",
                              "alpha": alpha, "lambda": lam})
                report.append({"task": task, "method": "CTRI_PUBLISHED", "calibrator": "clopper_pearson_npv",
                               "alpha": alpha, "cal_referral": float(1 - rel.mean()),
                               "cal_risk": float((lc[task] * rel).mean()),
                               "cal_conditional_crit_pos": float(lc[f"Y_{crit}"][rel].mean()) if rel.any() else 0.0})
    # standard practice + equal-risk recalibration of the U-gate (8)
    s_prim = task_scores(model, cal, "K_primary", base, lc["K_primary"])
    ts, tk = model["grids"]["K_primary"]["UGATE"]
    A_u = answered(s_prim["UGATE"], cal["key"], ts, tk)
    L_u = lc["K_primary"][:, None] * A_u
    for name, op in model["abn_points"].items():
        a = answered(base[0]["ABN"], cal["key"], np.array([op["ts"]]), np.array([op["tk"]]))[:, 0]
        r_op = float((lc["K_primary"] * a).mean())
        report.append({"task": "K_primary", "method": name, "calibrator": "fixed_tune", "alpha": None,
                       "cal_referral": float(1 - a.mean()), "cal_risk": r_op})
        # naive = empirical risk match (primary equal-risk comparison); ltt = conservative variant (Section 8)
        for cname in ("naive", "ltt"):
            g = (CALIBRATE[cname](L_u, r_op) if r_op > 0 else 0)
            rules.append({"task": "K_primary", "method": f"UGATE_eqrisk_{name}", "calibrator": cname, "alpha": r_op,
                          "index": g, "ts": float(ts[g]), "tk": float(tk[g])})
            report.append({"task": "K_primary", "method": f"UGATE_eqrisk_{name}", "calibrator": cname,
                           "alpha": r_op, "index": g, "cal_referral": float(1 - A_u[:, g].mean()),
                           "cal_risk": float(L_u[:, g].mean())})
    model["rules"] = rules
    model["n"]["CALIBRATION"] = len(y)
    model["n"]["CALIBRATION_unlabelled"] = int((m.sum(1) == 0).sum())
    return report


def apply_rules(model, feats, loss=None) -> dict:
    """Notebook 13 entry point: answered indicator per rule (True = ANSWER). No label is needed except ORACLE."""
    base = base_scores(model, feats)
    scores = {t: task_scores(model, feats, t, base, None if loss is None else loss[t]) for t in TASKS}
    out = {}
    for r in model["rules"]:
        name = f"{r['task']}|{r['method']}|{r['calibrator']}|{r['alpha']}"
        if r["method"] == "CTRI_PUBLISHED":
            lam = r["lambda"]
            out[name] = base[0][f"CTRI_{task_crit(r['task'])}"] <= (lam if lam is not None else -1)
            continue
        meth = "UGATE" if r["method"].startswith("UGATE_eqrisk") else r["method"]
        if meth == "ORACLE" and loss is None:
            continue
        out[name] = answered(scores[r["task"]][meth], feats["key"], np.array([r["ts"]]), np.array([r["tk"]]))[:, 0]
    for name, op in model["abn_points"].items():
        out[f"K_primary|{name}|fixed_tune|None"] = answered(base[0]["ABN"], feats["key"], np.array([op["ts"]]),
                                                            np.array([op["tk"]]))[:, 0]
    return out


def run(root, backbones=("A", "B"), n_jobs=-1, cache_dir=None):
    import joblib
    import sklearn
    root = Path(root)
    out = root / "fit12"
    out.mkdir(parents=True, exist_ok=True)
    models, ctxs = {}, {}
    for bb in backbones:
        if bb == "B" and not (root / "arrays" / "FIT_dense.npy").exists():
            log("Backbone B features not found (notebook 11 output); skipping B")
            continue
        models[bb], ctxs[bb] = fit_backbone(root, bb, n_jobs, cache_dir)
    # r0 from Backbone A only, then freeze targets BEFORE calibration labels exist in memory
    lgA = losses(ctxs["A"]["pg"], ctxs["A"]["yg"], ctxs["A"]["mg"])
    targets = freeze_targets(out, {c: float(lgA[f"K_{c}"].mean()) for c in CRITICAL_SETS})
    report = {}
    for bb, model in models.items():
        log(f"Backbone {bb}: gates and grids")
        fit_gates(model, ctxs[bb])
        log(f"Backbone {bb}: calibration")
        report[bb] = calibrate(model, root, targets)
    bundle = out / "bundle.joblib"
    joblib.dump({"protocol": PROTOCOL_ID, "models": models}, bundle)
    thr = {bb: m["rules"] + [{"method": k, **v} for k, v in m["abn_points"].items()] for bb, m in models.items()}
    json_write(out / "thresholds.json", thr)
    json_write(out / "calibration_report.json", report)
    code = Path(__file__)
    manifest = {"protocol": PROTOCOL_ID, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "git_commit": git_commit(code.parent), "code_sha256": sha256_file(code),
                "versions": {"python": platform.python_version(), "numpy": np.__version__,
                             "sklearn": sklearn.__version__, "joblib": joblib.__version__},
                "sha256": {f.name: sha256_file(f) for f in (out / "targets.json", bundle, out / "thresholds.json",
                                                            out / "calibration_report.json")},
                "counts": {bb: m["n"] for bb, m in models.items()},
                "heads": {bb: {k: {"C": v["C"], "T_pooled": v["T_pooled"], "n_fit": v["n_fit"]}
                               for k, v in m["heads"].items()} for bb, m in models.items()}}
    json_write(out / "fit12_manifest.json", manifest)
    log("done; frozen artefacts in", out)
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="local copy of MyDrive/arg_r1 (arrays/ and labels/labels_dev only)")
    ap.add_argument("--backbones", nargs="+", default=["A", "B"])
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--cache", default=None, help="folder for resumable head fits")
    a = ap.parse_args()
    run(a.root, a.backbones, a.jobs, a.cache)
