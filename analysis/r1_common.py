"""Shared constants and helpers for the preregistered revision (protocol ARG-JMI-R1).

Every rule here is quoted from OSF_protocol_draft.md. Changing a constant after registration is a
protocol deviation and must be logged.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path

PROTOCOL_ID = "ARG-JMI-R1"

# Section 4.1
SPLIT_SHA256 = "515997bd6649045d7443d60c59a4ce9f6cca6c478871b8f2fb13454462bedb2f"
JPG_DATASET = "mimic-cxr-jpg"
REPORT_DATASET = "mimic-cxr"
PHYSIONET_VERSION = "2.1.0"
SPLIT_FILE = "mimic-cxr-2.0.0-split.csv.gz"
METADATA_FILE = "mimic-cxr-2.0.0-metadata.csv.gz"
CHEXPERT_FILE = "mimic-cxr-2.0.0-chexpert.csv.gz"
NEGBIO_FILE = "mimic-cxr-2.0.0-negbio.csv.gz"
TESTSET_LABELED_FILE = "mimic-cxr-2.1.0-test-set-labeled.csv"
REPORTS_ZIP = "mimic-cxr-reports.zip"

# Section 6 (encoder pins)
BIOMEDCLIP_REPO = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
BIOMEDCLIP_COMMIT = "9f341de24bfb00180f1b847274256e9b65a3a32e"
BIOMEDCLIP_WEIGHTS_SHA256 = "52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be"
BIOMEDCLIP_CONFIG_SHA256 = "9a41f334a8c444678772c0ebb9ab854c97ab350bced3a17b803e258d39c23dc0"
TEXT_MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
TEXT_COMMIT = "eaa409b6b7c9380a5f2ba7a59aa97712ff30f386"
MAX_TOKENS = 192
THUMB_SIZE = 256  # Backbone B input cache: shorter side 256, centre crop 256x256, grayscale uint8

LABELS = ["No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion",
          "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion",
          "Pleural Other", "Fracture", "Support Devices"]

FRONTAL = ("PA", "AP")
SEALED_ROLES = ("PRIMARY_TEST", "CALIBRATION", "GATE_FIT")   # assigned by 10a
TEST_ROLES = ("PRIMARY_TEST", "SECONDARY_TEST")             # labels sealed until notebook 13
ALL_ROLES = ("FIT", "TUNE", "GATE_FIT", "CALIBRATION", "PRIMARY_TEST", "SECONDARY_TEST")

# Section 6 (text allowlist)
ALLOWED_SECTIONS = {"INDICATION", "HISTORY", "CLINICAL HISTORY", "CLINICAL INDICATION",
                    "REASON FOR EXAM", "REASON FOR EXAMINATION", "COMPARISON"}
_HEADER = re.compile(r"(?mi)^[ \t]*([A-Z][A-Z /_-]{1,60}):[ \t]*")
_FORBIDDEN = re.compile(r"(?im)\b(?:findings|impression|conclusion|interpretation)\s*:"
                        r"|^[ \t]*(?:findings|impression|conclusion|interpretation)[ \t]*$")


def context_only(report: str) -> str:
    """Keep allowlisted history sections; drop everything from the first diagnostic header on."""
    cut = _FORBIDDEN.search(report)
    if cut:
        report = report[:cut.start()]
    heads = list(_HEADER.finditer(report))
    chunks = []
    for k, h in enumerate(heads):
        end = heads[k + 1].start() if k + 1 < len(heads) else len(report)
        name = h.group(1).strip().upper()
        if name in ALLOWED_SECTIONS:
            chunks.append(name + ": " + report[h.end():end].strip())
    return "\n".join(chunks)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hkey(kind: str, value: str) -> str:
    """Label-blind ordering key (Section 4.4). Identical to 10a_seal_cohorts.py."""
    return hashlib.sha256(f"{PROTOCOL_ID}-{kind}:{value}".encode()).hexdigest()


def image_relpath(subject: str, study: str, dicom: str) -> str:
    return f"files/p{subject[:2]}/p{subject}/s{study}/{dicom}.jpg"


def report_relpath(subject: str, study: str) -> str:
    return f"files/p{subject[:2]}/p{subject}/s{study}.txt"


def read_metadata(path: Path, subjects: set[str] | None = None):
    """subject -> study -> [(dicom, view)]. View positions only; no labels."""
    images: dict[str, dict[str, list[tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s = r["subject_id"].strip()
            if subjects is None or s in subjects:
                images[s][r["study_id"].strip()].append((r["dicom_id"].strip(), (r["ViewPosition"] or "").strip()))
    return images


def frontal_of_study(ims: list[tuple[str, str]]):
    """PA preferred, then AP; smallest dicom_id. Returns (dicom, view) or None."""
    for view in FRONTAL:
        cands = sorted(d for d, v in ims if v == view)
        if cands:
            return cands[0], view
    return None


def choose_patient_study(studies: dict[str, list[tuple[str, str]]]):
    """One frontal study per patient by protocol hash (Section 4.4). Returns (study, dicom, view) or None."""
    frontal = [st for st, ims in studies.items() if frontal_of_study(ims)]
    if not frontal:
        return None
    st = min(frontal, key=lambda x: hkey("study", x))
    dicom, view = frontal_of_study(studies[st])
    return st, dicom, view


def json_write(path: Path, obj) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False, default=str), encoding="utf-8")
    tmp.replace(path)


UNSEAL_PHRASE = "notebook 13 locked run"


def open_sealed_labels(root: Path, phrase: str):
    """The only sanctioned reader of test labels (Section 4.4, 14).

    Refuses unless (i) the caller passes the unseal phrase, (ii) the pre-test OSF addendum file
    `osf_addendum.json` exists with a `protocol_locked_commit`, and (iii) the sealed file's hash
    matches the one recorded when it was written.
    """
    if phrase != UNSEAL_PHRASE:
        raise PermissionError("Sealed test labels may only be opened by notebook 13.")
    addendum = root / "osf_addendum.json"
    if not addendum.exists() or not json.loads(addendum.read_text()).get("protocol_locked_commit"):
        raise PermissionError("Register the pre-test OSF addendum (osf_addendum.json) before unsealing.")
    manifest = json.loads((root / "prepare_manifest.json").read_text())
    sealed = root / "labels" / "labels_SEALED_TEST_PRIVATE.csv.gz"
    if sha256_file(sealed) != manifest["sha256"]["labels_sealed_test"]:
        raise RuntimeError("Sealed label file hash changed since sealing.")
    return sealed


def labels_path_dev(root: Path) -> Path:
    return root / "labels" / "labels_dev_PRIVATE.csv.gz"


def assert_not_sealed(path: Path) -> None:
    if "SEALED" in Path(path).name.upper():
        raise PermissionError(f"{Path(path).name} is sealed; use open_sealed_labels from notebook 13.")


def env_flag(name: str, default: bool = False) -> bool:
    return os.environ.get(name, str(int(default))).strip().lower() in ("1", "true", "yes")
