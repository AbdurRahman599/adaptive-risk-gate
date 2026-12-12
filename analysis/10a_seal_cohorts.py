"""Step 10a of the preregistered revision: build the exposure ledger and seal the MIMIC role assignment.

Label-blind by construction. The script reads patient-ID ledgers, the never-used reserve list and
`mimic-cxr-2.0.0-metadata.csv.gz` (view positions only). It never opens a label file
(`*chexpert*`, `*negbio*`, `*test-set-labeled*`) and refuses to run if one is passed in.

Protocol references (OSF_protocol_draft.md): Section 4.2 roles, 4.3 exposure check, 4.4 sampling and sealing.

Outputs (private directory, never committed):
  exposure_union_PRIVATE.csv        every previously exposed subject_id with its source(s)
  roles_PRIVATE.csv                 one frontal study per sampled patient with its role
  test_subjects_sorted_PRIVATE.txt  sorted PRIMARY TEST subject_ids; its sha256 is registered on OSF
  seal_manifest.json                counts and hashes only (no identifiers): safe to share

Standard library only. Usage:
  python 10a_seal_cohorts.py --research <data root> --out <output folder>/sealed
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

PROTOCOL_ID = "ARG-JMI-R1"
N_TEST, N_CAL, N_GATEFIT = 8000, 5000, 5000
FRONTAL = ("PA", "AP")
LABEL_FILE_PATTERN = re.compile(r"chexpert|negbio|test-set-labeled", re.IGNORECASE)
SUBJECT_IN_PATH = re.compile(r"/p\d{2}/p(\d{8})(?:/|$)")

# Ledgers of previously exposed patients, relative to the --research data root.
CSV_LEDGERS = {
    "legacy_exclusions_14142": "analysis_20261016/v12_reconciliation/historical_patient_exclusions_PRIVATE.csv",
    "requested_DEVELOPMENT": "analysis_20261016/v12_source_cohort_requested_subjects__DEVELOPMENT.csv",
    "requested_FULL_V7_stage": "analysis_20261016/v12_source_cohort_requested_subjects__FULL.csv",
    "requested_FULL_V3": "analysis_20261016/v12_source_cohort_requested_subjects__FULL_V3.csv",
    "baseline_cohort": "analysis_20261016/baseline_cohort_PRIVATE.csv",
    "run_densenet_20261011": "real_run/runs/full_20261011_050338_038687/cohort_PRIVATE.csv",
    "run_biomedclip_20261015": "real_run/runs/full_20261015_171819_876684/cohort_PRIVATE.csv",
    "v13_fresh_2000": "real_run/runs/full_20261015_171819_876684/methodology_v13_final/"
                      "d8228aba22e5bffd9bc8/cohort_LOCKED_PRIVATE.csv",
}
PATH_LEDGERS = {
    "v4_confirmation_download_list": "analysis_20261016/v12_source_v4_confirmation_download_list.txt",
    "v4_confirmation_fetch": "analysis_20261016/v12_source_v4_confirmation_fetch.txt",
}
RESERVE = "analysis_20261016/v12_reconciliation/potential_reserve_reconciled_PRIVATE.csv"
METADATA = "real_run/data/mimic-cxr-jpg/mimic-cxr-2.0.0-metadata.csv.gz"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hkey(kind: str, value: str) -> str:
    return hashlib.sha256(f"{PROTOCOL_ID}-{kind}:{value}".encode()).hexdigest()


def guard(path: Path) -> Path:
    if LABEL_FILE_PATTERN.search(path.name):
        sys.exit(f"Refusing to read a label file: {path.name}")
    if not path.exists():
        sys.exit(f"Missing input: {path}")
    return path


def read_subjects_csv(path: Path) -> set[str]:
    with open(guard(path), newline="", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        if "subject_id" not in (rows.fieldnames or []):
            sys.exit(f"No subject_id column in {path}")
        return {r["subject_id"].strip() for r in rows if r["subject_id"].strip()}


def read_subjects_paths(path: Path) -> set[str]:
    text = guard(path).read_text(encoding="utf-8", errors="replace")
    return set(SUBJECT_IN_PATH.findall(text.replace("\\", "/")))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--research", type=Path, required=True, help="Root of the local data folder")
    ap.add_argument("--out", type=Path, required=True, help="Private output directory")
    ap.add_argument("--extra-ledger", type=Path, action="append", default=[],
                    help="Additional CSV (subject_id column) or path list of exposed patients, e.g. from Google Drive")
    args = ap.parse_args()
    root, out = args.research, args.out
    out.mkdir(parents=True, exist_ok=True)
    for name in ("roles_PRIVATE.csv", "test_subjects_sorted_PRIVATE.txt", "seal_manifest.json"):
        if (out / name).exists():
            sys.exit(f"{out / name} already exists. Sealing runs once; move the old output away deliberately.")

    inputs: dict[str, dict] = {}

    # 1. Exposure ledger union (Section 4.3 step 2)
    sources: dict[str, set[str]] = defaultdict(set)
    ledgers = [(k, root / v, read_subjects_csv) for k, v in CSV_LEDGERS.items()]
    ledgers += [(k, root / v, read_subjects_paths) for k, v in PATH_LEDGERS.items()]
    for p in args.extra_ledger:
        reader = read_subjects_csv if p.suffix.lower() == ".csv" else read_subjects_paths
        ledgers.append((f"extra:{p.name}", p, reader))
    for key, path, reader in ledgers:
        ids = reader(path)
        inputs[key] = {"file": path.name, "sha256": sha256_file(path), "patients": len(ids)}
        for s in ids:
            sources[s].add(key)
    exposed = set(sources)

    # 2. Never-used reserve (official train/validate, already cleaned of the mounted-census exposures)
    reserve_path = guard(root / RESERVE)
    inputs["reserve_reconciled"] = {"file": reserve_path.name, "sha256": sha256_file(reserve_path)}
    split_of: dict[str, str] = {}
    with open(reserve_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            split_of[r["subject_id"].strip()] = r["split"].strip()
    inputs["reserve_reconciled"]["patients"] = len(split_of)
    bad_split = {s for s, sp in split_of.items() if sp not in ("train", "validate")}
    if bad_split:
        sys.exit(f"{len(bad_split)} reserve patients are not in official train/validate (official test leaked?)")

    reserve_validate = {s for s, sp in split_of.items() if sp == "validate"}
    pool = {s for s, sp in split_of.items() if sp == "train"} - exposed  # step 2 + step 3

    # 3. Label-blind study selection from metadata (Section 4.4)
    meta_path = guard(root / METADATA)
    inputs["metadata"] = {"file": meta_path.name, "sha256": sha256_file(meta_path)}
    images: dict[str, dict[str, list[tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    with gzip.open(meta_path, "rt", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s = r["subject_id"].strip()
            if s in pool:
                images[s][r["study_id"].strip()].append((r["dicom_id"].strip(), (r["ViewPosition"] or "").strip()))

    def choose(subject: str):
        studies = images.get(subject, {})
        frontal_studies = [st for st, ims in studies.items() if any(v in FRONTAL for _, v in ims)]
        if not frontal_studies:
            return None
        st = min(frontal_studies, key=lambda x: hkey("study", x))
        ims = studies[st]
        front = sorted((d for d, v in ims if v == "PA")) or sorted((d for d, v in ims if v == "AP"))
        lat = sorted(d for d, v in ims if v in ("LATERAL", "LL"))
        return st, front[0], ("PA" if any(v == "PA" for _, v in ims) else "AP"), (lat[0] if lat else "")

    eligible = sorted((s for s in pool if choose(s) is not None), key=lambda s: hkey("patient", s))
    need = N_TEST + N_CAL + N_GATEFIT
    if len(eligible) < need:
        sys.exit(f"Only {len(eligible)} eligible never-used patients; protocol needs {need}.")

    roles = ([("PRIMARY_TEST", s) for s in eligible[:N_TEST]]
             + [("CALIBRATION", s) for s in eligible[N_TEST:N_TEST + N_CAL]]
             + [("GATE_FIT", s) for s in eligible[N_TEST + N_CAL:need]])

    # 4. Invariants
    assigned = [s for _, s in roles]
    assert len(assigned) == len(set(assigned)), "patient assigned twice"
    assert not set(assigned) & exposed, "exposed patient assigned to a fresh role"
    assert not set(assigned) & reserve_validate, "official-validate patient assigned outside TUNE"

    # 5. Write outputs
    with open(out / "exposure_union_PRIVATE.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subject_id", "sources"])
        for s in sorted(exposed, key=int):
            w.writerow([s, ";".join(sorted(sources[s]))])
    with open(out / "roles_PRIVATE.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["role", "order", "subject_id", "study_id", "dicom_id", "view", "lateral_dicom_id"])
        for i, (role, s) in enumerate(roles):
            st, dicom, view, lat = choose(s)
            w.writerow([role, i, s, st, dicom, view, lat])

    test_sorted = sorted((s for role, s in roles if role == "PRIMARY_TEST"), key=int)
    test_blob = ("\n".join(test_sorted) + "\n").encode()
    (out / "test_subjects_sorted_PRIVATE.txt").write_bytes(test_blob)

    exposure_blob = ("\n".join(sorted(exposed, key=int)) + "\n").encode()
    by_role = defaultdict(lambda: {"patients": 0, "with_lateral": 0, "PA": 0, "AP": 0})
    for role, s in roles:
        _, _, view, lat = choose(s)
        by_role[role]["patients"] += 1
        by_role[role][view] += 1
        by_role[role]["with_lateral"] += bool(lat)

    manifest = {
        "protocol": PROTOCOL_ID,
        "step": "10a_seal_cohorts",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "script_sha256": sha256_file(Path(__file__)),
        "label_files_read": False,
        "inputs": inputs,
        "counts": {
            "exposed_union": len(exposed),
            "reserve_total": len(split_of),
            "reserve_validate_held_for_TUNE": len(reserve_validate),
            "reserve_train_exposed_removed": sum(1 for s, sp in split_of.items() if sp == "train" and s in exposed),
            "pool_after_exclusion": len(pool),
            "pool_without_frontal_in_metadata": len(pool) - len(eligible),
            "eligible": len(eligible),
            "unassigned_eligible": len(eligible) - need,
        },
        "roles": dict(by_role),
        "hash_rules": {
            "patient_order": f'sha256("{PROTOCOL_ID}-patient:" + subject_id), ascending',
            "study_choice": f'min sha256("{PROTOCOL_ID}-study:" + study_id) among studies with a PA/AP image; '
                            "PA preferred, then smallest dicom_id",
            "test_list_hash": "sha256 of sorted (numeric) PRIMARY TEST subject_ids, newline-separated, trailing newline",
        },
        "sha256": {
            "test_subject_list": hashlib.sha256(test_blob).hexdigest(),
            "exposure_union_list": hashlib.sha256(exposure_blob).hexdigest(),
            "roles_file": sha256_file(out / "roles_PRIVATE.csv"),
        },
    }
    (out / "seal_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("counts", "roles", "sha256")}, indent=2))


if __name__ == "__main__":
    main()
