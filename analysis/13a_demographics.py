"""Step 13a (local, stdlib): label-free demographics for the subgroup audit (protocol Section 13.4).

Writes demographics_PRIVATE.csv: subject_id, sex, anchor_age, anchor_year, race_group for every subject in the
MIMIC-CXR metadata. Reads only MIMIC-IV hosp/patients and hosp/admissions; no finding label is read.
Race grouping and the patient-level rule are fixed here, before any test result exists:
  - each admission's race string -> one of White, Black, Asian, Hispanic/Latino, Other, Unknown
  - patient group = most frequent known group over admissions; ties -> the earliest admission's; none -> Unknown
Age at study is computed in step 13 as anchor_age + (study year - anchor_year), from the CXR metadata StudyDate.

    python 13a_demographics.py --mimiciv <.../mimiciv/3.1> --metadata <mimic-cxr-2.0.0-metadata.csv.gz> --out <file>
"""
from __future__ import annotations

import argparse
import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path


def race_group(s: str) -> str:
    s = (s or "").upper().strip()
    if s.startswith("WHITE") or s == "PORTUGUESE":
        return "White"
    if s.startswith("BLACK"):
        return "Black"
    if s.startswith("ASIAN"):
        return "Asian"
    if s.startswith("HISPANIC") or s == "SOUTH AMERICAN":
        return "Hispanic/Latino"
    if s in ("UNKNOWN", "UNABLE TO OBTAIN", "PATIENT DECLINED TO ANSWER", ""):
        return "Unknown"
    return "Other"   # OTHER, AMERICAN INDIAN/ALASKA NATIVE, NATIVE HAWAIIAN OR OTHER PACIFIC ISLANDER, MULTIPLE RACE/ETHNICITY


def main(mimiciv: Path, metadata: Path, out: Path) -> None:
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    subjects = set()
    with gzip.open(metadata, "rt", newline="") as f:
        for r in csv.DictReader(f):
            subjects.add(r["subject_id"])
    pats = {}
    with gzip.open(mimiciv / "hosp" / "patients.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["subject_id"] in subjects:
                pats[r["subject_id"]] = r
    adm = defaultdict(list)
    with gzip.open(mimiciv / "hosp" / "admissions.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["subject_id"] in subjects:
                adm[r["subject_id"]].append((r["admittime"], race_group(r["race"])))
    n_unknown = 0
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subject_id", "sex", "anchor_age", "anchor_year", "race_group"])
        for s in sorted(subjects):
            p = pats.get(s, {})
            known = sorted((t, g) for t, g in adm.get(s, []) if g != "Unknown")
            if known:
                c = Counter(g for _, g in known)
                top = max(c.values())
                tied = {g for g, k in c.items() if k == top}
                grp = next(g for _, g in known if g in tied)
            else:
                grp = "Unknown"
                n_unknown += 1
            w.writerow([s, p.get("gender", ""), p.get("anchor_age", ""), p.get("anchor_year", ""), grp])
    print(f"{len(subjects)} subjects, {len(pats)} in MIMIC-IV patients, {n_unknown} race Unknown -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimiciv", required=True, type=Path)
    ap.add_argument("--metadata", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    main(a.mimiciv, a.metadata, a.out)
