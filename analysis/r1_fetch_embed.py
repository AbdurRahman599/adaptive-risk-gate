"""Step 10b of protocol ARG-JMI-R1: role plan, label sealing, image/report acquisition and frozen embeddings.

Run from the Colab notebook `10b_fetch_embed.ipynb` (functions are called in the notebook kernel so the
PhysioNet password prompt works). Stages, each resumable:

  prepare(cfg)        metadata + reports zip, split-file hash check, role plan for all six roles,
                      re-derivation check of the sealed 10a roles, label routing (dev vs SEALED test)
  index_available(cfg) inventory of images already on Drive (folder + tar archives)
  embed_images(cfg)   BiomedCLIP (pinned) image embeddings + 256 px grayscale thumbnails, sharded per role;
                      images come from Drive when present, otherwise wget from PhysioNet (FIT never downloads)
  embed_text(cfg)     history-only context (Section 6 allowlist) + BiomedBERT (pinned) embeddings
  assemble(cfg)       one array file per role (no labels attached)

Nothing here reads a label value for a test role. Test-role label rows are routed unread into
labels/labels_SEALED_TEST_PRIVATE.csv.gz, whose hash is logged; only notebook 13 may open it.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import os
import re
import shutil
import stat
import subprocess
import tarfile
import threading
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from getpass import getpass
from pathlib import Path

from r1_common import (ALL_ROLES, BIOMEDCLIP_COMMIT, BIOMEDCLIP_CONFIG_SHA256, BIOMEDCLIP_REPO,
                       BIOMEDCLIP_WEIGHTS_SHA256, CHEXPERT_FILE, JPG_DATASET, LABELS, MAX_TOKENS,
                       METADATA_FILE, NEGBIO_FILE, PHYSIONET_VERSION, REPORT_DATASET, REPORTS_ZIP,
                       SEALED_ROLES, SPLIT_FILE, SPLIT_SHA256, TESTSET_LABELED_FILE, TEST_ROLES,
                       TEXT_COMMIT, TEXT_MODEL, THUMB_SIZE, choose_patient_study, context_only,
                       frontal_of_study, image_relpath, json_write, read_metadata, report_relpath,
                       sha256_file)

PLAN_COLUMNS = ["role", "subject_id", "study_id", "dicom_id", "view"]


def default_cfg(drive_root="/content/drive/MyDrive"):
    d = Path(drive_root)
    return {
        "root": d / "arg_r1",                                   # all revision outputs
        "sealed_dir": d / "arg_r1" / "sealed",                  # copy of 8_revision_JMI/sealed
        "image_dirs": [d / "adaptive_risk_gate_clean" / "data" / "mimic-cxr-jpg"],
        "image_tars": [d / "adaptive_risk_gate_mimic_cxr_jpg" / "stage_images.tar"],
        "scratch": Path("/content/r1_scratch"),
        "download_workers": 4,
        "download_fit": False,                                  # protocol: FIT uses images already held
        "batch_size": 32,
        "shard_size": 256,
        "allow_runtime_change": False,
    }


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- PhysioNet transport
class PhysioNet:
    """wget over HTTPS with a temporary ~/.netrc (0600) that is restored on close()."""

    def __init__(self, workers=4):
        self.workers = workers
        self.netrc = Path.home() / ".netrc"
        self.backup = None
        self.mode = None
        self.ready = False

    def open(self):
        if self.ready:
            return
        if shutil.which("wget") is None:
            raise RuntimeError("GNU wget missing: !apt-get -qq install -y wget")
        user = os.environ.get("PHYSIONET_USERNAME", "").strip() or input("PhysioNet username: ").strip()
        pwd = getpass("PhysioNet password (hidden): ")
        if not user or not pwd or any(c in user + pwd for c in "\r\n\x00"):
            raise ValueError("Invalid credentials input.")
        if self.netrc.is_symlink():
            raise RuntimeError("Refusing to replace a symlink at ~/.netrc")
        if self.netrc.exists():
            self.backup = self.netrc.read_bytes()
            self.mode = stat.S_IMODE(self.netrc.stat().st_mode)
        q = lambda v: '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
        fd = os.open(self.netrc, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(f"machine physionet.org login {q(user)} password {q(pwd)}\n")
        del pwd
        self.ready = True

    def close(self):
        if self.backup is None:
            self.netrc.unlink(missing_ok=True)
        else:
            self.netrc.write_bytes(self.backup)
            self.netrc.chmod(self.mode)
        self.ready = False

    def get(self, dataset: str, relative: str, dest: Path, kind: str) -> bool:
        """Download one file. True = saved and validated, False = HTTP 404. Raises on auth errors."""
        self.open()
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".partial")
        url = f"https://physionet.org/files/{dataset}/{PHYSIONET_VERSION}/{relative}"
        base = ["wget", "--no-verbose", "--continue", "--timeout=180", "--tries=1", "-O", str(part)]
        for attempt in range(3):
            try:
                p = subprocess.run(base + [url], capture_output=True, text=True, timeout=1800)
                m = re.search(r"ERROR\s+(\d{3})", p.stderr or "")
                code = int(m.group(1)) if m else None
                if code in (401, 403, 404):
                    p = subprocess.run(base + ["--auth-no-challenge", url], capture_output=True, text=True, timeout=1800)
                    m = re.search(r"ERROR\s+(\d{3})", p.stderr or "")
                    code = int(m.group(1)) if m else None
                if code in (401, 403):
                    part.unlink(missing_ok=True)
                    raise PermissionError(f"HTTP {code} from PhysioNet for {dataset}; check access/credentials.")
                if code == 404:
                    part.unlink(missing_ok=True)
                    return False
                if p.returncode != 0:
                    raise RuntimeError(f"wget exit {p.returncode}")
                validate(part, kind)
                part.replace(dest)
                return True
            except PermissionError:
                raise
            except Exception as e:  # noqa: BLE001  (retry transient failures; partial kept for resume)
                if kind == "image":
                    part.unlink(missing_ok=True)
                if attempt == 2:
                    raise RuntimeError(f"Download failed after retries: {relative} ({type(e).__name__})") from None
                time.sleep(2 ** attempt)
        return False


def validate(path: Path, kind: str) -> None:
    if not path.exists() or path.stat().st_size == 0:
        raise ValueError("empty download")
    if kind == "image":
        from PIL import Image
        with Image.open(path) as im:
            im.verify()
    elif kind in ("csv.gz",):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            f.readline()
    elif kind == "zip":
        with zipfile.ZipFile(path) as z:
            if z.testzip() is not None:
                raise ValueError("corrupt zip")
    elif kind == "csv":
        head = path.read_text(encoding="utf-8", errors="replace")[:1000].lower()
        if "<html" in head or "<!doctype" in head:
            raise ValueError("HTML instead of CSV")


# ----------------------------------------------------------------------------- stage 1: prepare
def _meta(cfg) -> Path:
    return Path(cfg["root"]) / "meta"


def fetch_metadata(cfg, net: PhysioNet) -> None:
    meta = _meta(cfg)
    wanted = [(JPG_DATASET, SPLIT_FILE, "csv.gz"), (JPG_DATASET, METADATA_FILE, "csv.gz"),
              (JPG_DATASET, CHEXPERT_FILE, "csv.gz"), (JPG_DATASET, NEGBIO_FILE, "csv.gz"),
              (JPG_DATASET, TESTSET_LABELED_FILE, "csv"), (REPORT_DATASET, REPORTS_ZIP, "zip")]
    for dataset, name, kind in wanted:
        dest = meta / name
        if dest.exists():
            continue
        log("downloading", name)
        if not net.get(dataset, name, dest, kind):
            raise FileNotFoundError(f"{name} not found on PhysioNet ({dataset} {PHYSIONET_VERSION})")


def _read_csv_gz(path: Path):
    with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def prepare(cfg) -> dict:
    root = Path(cfg["root"])
    root.mkdir(parents=True, exist_ok=True)
    out_manifest = root / "prepare_manifest.json"
    if out_manifest.exists():
        log("prepare already done:", out_manifest)
        return json.loads(out_manifest.read_text())

    sealed = Path(cfg["sealed_dir"])
    seal = json.loads((sealed / "seal_manifest.json").read_text())
    if sha256_file(sealed / "roles_PRIVATE.csv") != seal["sha256"]["roles_file"]:
        raise RuntimeError("roles_PRIVATE.csv does not match seal_manifest.json")

    net = PhysioNet(cfg["download_workers"])
    try:
        fetch_metadata(cfg, net)
    finally:
        net.close()
    meta = _meta(cfg)
    if sha256_file(meta / SPLIT_FILE) != SPLIT_SHA256:
        raise RuntimeError("Official split file hash differs from the protocol (Section 4.1).")

    # Official split, patient level
    split_of: dict[str, str] = {}
    for r in _read_csv_gz(meta / SPLIT_FILE):
        s, sp = r["subject_id"].strip(), r["split"].strip()
        if split_of.setdefault(s, sp) != sp:
            raise RuntimeError("A patient appears in two official splits.")
    images = read_metadata(meta / METADATA_FILE)

    # Sealed roles from 10a: re-derive and compare (catches any drift in the selection rule)
    plan: list[dict] = []
    role_of: dict[str, str] = {}
    with open(sealed / "roles_PRIVATE.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s = r["subject_id"]
            if split_of.get(s) != "train":
                raise RuntimeError("A sealed-role patient is not in the official train split.")
            st, dicom, view = choose_patient_study(images[s])
            if (st, dicom) != (r["study_id"], r["dicom_id"]):
                raise RuntimeError("Study re-derivation disagrees with the sealed roles file.")
            plan.append(dict(role=r["role"], subject_id=s, study_id=st, dicom_id=dicom, view=view))
            role_of[s] = r["role"]
    assert set(role_of.values()) == set(SEALED_ROLES)

    exposed = set()
    with open(sealed / "exposure_union_PRIVATE.csv", newline="", encoding="utf-8") as f:
        exposed = {r["subject_id"] for r in csv.DictReader(f)}

    def add_patient_level(role, subjects):
        for s in sorted(subjects, key=int):
            ch = choose_patient_study(images.get(s, {}))
            if ch:
                plan.append(dict(role=role, subject_id=s, study_id=ch[0], dicom_id=ch[1], view=ch[2]))
                role_of[s] = role

    def add_study_level(role, subjects):
        for s in sorted(subjects, key=int):
            added = False
            for st in sorted(images.get(s, {})):
                fr = frontal_of_study(images[s][st])
                if fr:
                    plan.append(dict(role=role, subject_id=s, study_id=st, dicom_id=fr[0], view=fr[1]))
                    added = True
            if added:
                role_of[s] = role

    add_patient_level("TUNE", {s for s, sp in split_of.items() if sp == "validate"})
    add_study_level("SECONDARY_TEST", {s for s, sp in split_of.items() if sp == "test"})
    sealed_subjects = {s for s, r in role_of.items() if r in SEALED_ROLES}
    fit_subjects = {s for s in exposed if split_of.get(s) == "train"} - sealed_subjects
    add_study_level("FIT", fit_subjects)

    # Invariants: each subject in exactly one role; roles respect the official split
    per_subject = defaultdict(set)
    for p in plan:
        per_subject[p["subject_id"]].add(p["role"])
    if any(len(v) > 1 for v in per_subject.values()):
        raise RuntimeError("A patient was assigned to more than one role.")
    for p in plan:
        sp = split_of[p["subject_id"]]
        ok = {"TUNE": "validate", "SECONDARY_TEST": "test"}.get(p["role"], "train")
        if sp != ok:
            raise RuntimeError(f"Role {p['role']} contains a patient from official {sp}.")

    with open(root / "plan_PRIVATE.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PLAN_COLUMNS)
        w.writeheader()
        w.writerows(plan)

    # Label routing (values are copied, never inspected)
    labels_dir = root / "labels"
    labels_dir.mkdir(exist_ok=True)
    study_subject = {st: s for s, studies in images.items() for st in studies}
    dev_path = labels_dir / "labels_dev_PRIVATE.csv.gz"
    sealed_path = labels_dir / "labels_SEALED_TEST_PRIVATE.csv.gz"
    header = ["source", "subject_id", "study_id"] + LABELS
    routed = Counter()
    with gzip.open(dev_path, "wt", newline="", encoding="utf-8") as fd, \
            gzip.open(sealed_path, "wt", newline="", encoding="utf-8") as fs:
        wd, ws = csv.writer(fd), csv.writer(fs)
        wd.writerow(header)
        ws.writerow(header)

        def route(source, rows):
            for r in rows:
                st = r["study_id"].strip()
                s = (r.get("subject_id") or study_subject.get(st, "")).strip()
                role = role_of.get(s)
                if role is None:
                    continue
                absent = [lab for lab in LABELS if lab not in r]
                if absent:  # header mismatch: route nothing from this source, record it, keep going
                    routed[(source, "skipped_header_mismatch")] = len(absent)
                    log(f"{source}: label columns not found {absent}; source skipped (header only inspected)")
                    return
                row = [source, s, st] + [r[lab] for lab in LABELS]
                (ws if role in TEST_ROLES else wd).writerow(row)
                routed[(source, "sealed" if role in TEST_ROLES else "dev")] += 1

        route("chexpert", _read_csv_gz(meta / CHEXPERT_FILE))
        route("negbio", _read_csv_gz(meta / NEGBIO_FILE))
        with open(meta / TESTSET_LABELED_FILE, newline="", encoding="utf-8") as f:
            route("radiologist_report", csv.DictReader(f))

    counts = Counter(p["role"] for p in plan)
    patients = {role: len({p["subject_id"] for p in plan if p["role"] == role}) for role in ALL_ROLES}
    manifest = {
        "protocol": "ARG-JMI-R1", "step": "10b_prepare",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_sha256": {"r1_fetch_embed.py": sha256_file(Path(__file__)),
                        "r1_common.py": sha256_file(Path(__file__).with_name("r1_common.py"))},
        "seal_test_list_sha256": seal["sha256"]["test_subject_list"],
        "studies_per_role": dict(counts), "patients_per_role": patients,
        "exposed_not_in_train": len([s for s in exposed if split_of.get(s) != "train"]),
        "labels_routed": {f"{a}:{b}": n for (a, b), n in routed.items()},
        "sha256": {"split": SPLIT_SHA256, "metadata": sha256_file(meta / METADATA_FILE),
                   "chexpert": sha256_file(meta / CHEXPERT_FILE), "negbio": sha256_file(meta / NEGBIO_FILE),
                   "testset_labeled": sha256_file(meta / TESTSET_LABELED_FILE),
                   "reports_zip": sha256_file(meta / REPORTS_ZIP),
                   "plan": sha256_file(root / "plan_PRIVATE.csv"),
                   "labels_dev": sha256_file(dev_path), "labels_sealed_test": sha256_file(sealed_path)},
    }
    json_write(out_manifest, manifest)
    log(json.dumps({k: manifest[k] for k in ("studies_per_role", "patients_per_role", "labels_routed")}, indent=1))
    return manifest


def read_plan(cfg) -> list[dict]:
    with open(Path(cfg["root"]) / "plan_PRIVATE.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------------- stage 2: inventory
def index_available(cfg) -> dict:
    """dicom_id -> source ('dir', path) or ('tar', tar_path, member). Cached on Drive."""
    path = Path(cfg["root"]) / "available_index_PRIVATE.json"
    if path.exists():
        return json.loads(path.read_text())
    idx: dict[str, list] = {}
    for d in cfg["image_dirs"]:
        d = Path(d)
        if not d.exists():
            log("missing image dir (skipped):", d)
            continue
        n = 0
        for p in d.rglob("*.jpg"):
            idx.setdefault(p.stem, ["dir", str(p)])
            n += 1
        log(f"{d}: {n} jpg")
    for t in cfg["image_tars"]:
        t = Path(t)
        if not t.exists():
            log("missing tar (skipped):", t)
            continue
        n = 0
        with tarfile.open(t, "r:") as tf:
            for m in tf:
                if m.isfile() and m.name.endswith(".jpg"):
                    idx.setdefault(Path(m.name).stem, ["tar", str(t), m.name])
                    n += 1
        log(f"{t.name}: {n} jpg")
    json_write(path, idx)
    return idx


# ----------------------------------------------------------------------------- encoders
def runtime_info(device: str) -> dict:
    import importlib.metadata as md
    import torch
    return {"torch": torch.__version__, "open_clip": md.version("open_clip_torch"),
            "transformers": md.version("transformers"), "device": device,
            "precision": "float32; TF32 disabled"}


def check_runtime(cfg, device: str) -> None:
    """All roles must be embedded with the same library versions (devices may differ; recorded per shard)."""
    path = Path(cfg["root"]) / "encoder_runtime.json"
    now = runtime_info(device)
    if path.exists():
        first = json.loads(path.read_text())
        diff = {k: (first[k], now[k]) for k in ("torch", "open_clip", "transformers") if first[k] != now[k]}
        if diff and not cfg["allow_runtime_change"]:
            raise RuntimeError(f"Library versions changed since the first embedding session: {diff}. "
                               "Install the recorded versions, or log a deviation and set allow_runtime_change.")
    else:
        json_write(path, now)


class ImageEncoder:
    def __init__(self, cfg):
        import torch
        import open_clip
        from huggingface_hub import hf_hub_download
        from open_clip.factory import _MODEL_CONFIGS
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        check_runtime(cfg, self.device)
        cache = str(Path(cfg["scratch"]) / "hf")
        cfg_path = hf_hub_download(BIOMEDCLIP_REPO, "open_clip_config.json", revision=BIOMEDCLIP_COMMIT, cache_dir=cache)
        w_path = hf_hub_download(BIOMEDCLIP_REPO, "open_clip_pytorch_model.bin", revision=BIOMEDCLIP_COMMIT, cache_dir=cache)
        if sha256_file(Path(w_path)) != BIOMEDCLIP_WEIGHTS_SHA256 or sha256_file(Path(cfg_path)) != BIOMEDCLIP_CONFIG_SHA256:
            raise RuntimeError("BiomedCLIP files differ from the pinned hashes.")
        conf = json.loads(Path(cfg_path).read_text())
        name = "arg_biomedclip_" + BIOMEDCLIP_COMMIT[:12]
        _MODEL_CONFIGS[name] = conf["model_cfg"]
        self.model, _, self.transform = open_clip.create_model_and_transforms(
            name, pretrained=w_path, **{f"image_{k}": v for k, v in conf["preprocess_cfg"].items()})
        self.model = self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        log("BiomedCLIP ready on", self.device)

    def __call__(self, pil_images):
        import numpy as np
        batch = self.torch.stack([self.transform(im.convert("RGB")) for im in pil_images]).to(self.device)
        with self.torch.inference_mode():
            z = self.model.encode_image(batch).float().cpu().numpy()
        assert z.shape[1] == 512 and np.isfinite(z).all()
        return z


def thumbnail(pil_image):
    import numpy as np
    from PIL import Image
    im = pil_image.convert("L")
    w, h = im.size
    s = THUMB_SIZE / min(w, h)
    im = im.resize((max(THUMB_SIZE, round(w * s)), max(THUMB_SIZE, round(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - THUMB_SIZE) // 2, (h - THUMB_SIZE) // 2
    return np.asarray(im.crop((left, top, left + THUMB_SIZE, top + THUMB_SIZE)), dtype=np.uint8)


# ----------------------------------------------------------------------------- shards
class ShardWriter:
    """Appends (dicom_id, embedding, thumbnail) records to emb/<role>/shard_NNNNN.npz atomically."""

    def __init__(self, cfg, role, device):
        self.dir = Path(cfg["root"]) / "emb" / role
        self.dir.mkdir(parents=True, exist_ok=True)
        self.size = cfg["shard_size"]
        self.device = device
        self.buf = []

    @staticmethod
    def done_ids(cfg, role) -> set[str]:
        import numpy as np
        d = Path(cfg["root"]) / "emb" / role
        ids = set()
        for p in sorted(d.glob("shard_*.npz")) if d.exists() else []:
            with np.load(p, allow_pickle=False) as z:
                ids.update(z["dicom_id"].tolist())
        return ids

    def add(self, dicom, emb, thumb):
        self.buf.append((dicom, emb, thumb))
        if len(self.buf) >= self.size:
            self.flush()

    def flush(self):
        import numpy as np
        if not self.buf:
            return
        k = len(list(self.dir.glob("shard_*.npz")))
        final = self.dir / f"shard_{k:05d}.npz"
        tmp = self.dir / f"tmp_{k:05d}.npz"  # not matched by shard_*.npz if a session dies mid-write
        ids, embs, thumbs = zip(*self.buf)
        np.savez(tmp, dicom_id=np.array(ids, dtype="U64"), bio=np.stack(embs).astype("float32"),
                 thumb=np.stack(thumbs).astype("uint8"), device=np.array(self.device))
        tmp.replace(final)
        self.buf = []


# ----------------------------------------------------------------------------- stage 3: images
def require_registration(cfg, roles) -> None:
    """Protocol Section 0: no test image is downloaded or embedded before the OSF registration exists."""
    if not set(roles) & set(TEST_ROLES):
        return
    reg = Path(cfg["root"]) / "osf_registration.json"
    doi = json.loads(reg.read_text()).get("doi", "").strip() if reg.exists() else ""
    if not doi:
        raise PermissionError(
            "PRIMARY_TEST / SECONDARY_TEST are locked until the protocol is registered on OSF. "
            "After registering, create arg_r1/osf_registration.json with {\"doi\": \"10.17605/OSF.IO/...\"}.")


def embed_images(cfg, roles=ALL_ROLES) -> dict:
    from PIL import Image
    require_registration(cfg, roles)
    plan = [p for p in read_plan(cfg) if p["role"] in roles]
    idx = index_available(cfg)
    enc = ImageEncoder(cfg)
    missing_path = Path(cfg["root"]) / "missing_images_PRIVATE.csv"
    missing = {}
    if missing_path.exists():
        with open(missing_path, newline="", encoding="utf-8") as f:
            missing = {r["dicom_id"]: r["reason"] for r in csv.DictReader(f)}
    stats = Counter()

    def record_missing(dicoms, reason):
        for d in [dicoms] if isinstance(dicoms, str) else dicoms:
            missing[d] = reason
        with open(missing_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["dicom_id", "reason"])
            w.writerows(sorted(missing.items()))

    def encode_batch(writer, items):
        """items: list of (dicom, PIL image)."""
        for start in range(0, len(items), cfg["batch_size"]):
            chunk = items[start:start + cfg["batch_size"]]
            z = enc([im for _, im in chunk])
            for (dicom, im), vec in zip(chunk, z):
                writer.add(dicom, vec, thumbnail(im))

    for role in roles:
        rows = [p for p in plan if p["role"] == role]
        done = ShardWriter.done_ids(cfg, role)
        todo = [p for p in rows if p["dicom_id"] not in done and p["dicom_id"] not in missing]
        log(f"{role}: {len(rows)} planned, {len(done)} done, {len(todo)} to do")
        if not todo:
            continue
        writer = ShardWriter(cfg, role, enc.device)
        from_dir = [p for p in todo if idx.get(p["dicom_id"], [None])[0] == "dir"]
        from_tar = defaultdict(dict)
        for p in todo:
            src = idx.get(p["dicom_id"])
            if src and src[0] == "tar":
                from_tar[src[1]][src[2]] = p
        to_download = [p for p in todo if p["dicom_id"] not in idx]

        # (a) Drive folder
        batch = []
        for p in from_dir:
            try:
                with Image.open(idx[p["dicom_id"]][1]) as im:
                    im.load()
                    batch.append((p["dicom_id"], im.copy()))
            except OSError:
                record_missing(p["dicom_id"], "unreadable_on_drive")
                continue
            if len(batch) >= cfg["batch_size"]:
                encode_batch(writer, batch)
                stats[(role, "drive")] += len(batch)
                batch = []
        encode_batch(writer, batch)
        stats[(role, "drive")] += len(batch)
        writer.flush()

        # (b) tar archives, streamed sequentially
        for tar_path, members in from_tar.items():
            batch = []
            with tarfile.open(tar_path, "r|") as tf:
                for m in tf:
                    p = members.get(m.name)
                    if p is None:
                        continue
                    try:
                        data = tf.extractfile(m).read()
                        im = Image.open(io.BytesIO(data))
                        im.load()
                        batch.append((p["dicom_id"], im))
                    except OSError:
                        record_missing(p["dicom_id"], "unreadable_in_tar")
                    if len(batch) >= cfg["batch_size"]:
                        encode_batch(writer, batch)
                        stats[(role, "tar")] += len(batch)
                        batch = []
            encode_batch(writer, batch)
            stats[(role, "tar")] += len(batch)
            writer.flush()

        # (c) PhysioNet download (never for FIT unless explicitly allowed)
        if role == "FIT" and not cfg["download_fit"]:
            record_missing([p["dicom_id"] for p in to_download], "fit_not_held")
            to_download = []
        if to_download:
            scratch = Path(cfg["scratch"]) / "img"
            net = PhysioNet(cfg["download_workers"])
            net.open()
            try:
                for start in range(0, len(to_download), 64):
                    chunk = to_download[start:start + 64]

                    def one(p):
                        rel = image_relpath(p["subject_id"], p["study_id"], p["dicom_id"])
                        dest = scratch / f"{p['dicom_id']}.jpg"
                        try:
                            return p, dest if net.get(JPG_DATASET, rel, dest, "image") else None
                        except RuntimeError:
                            return p, None

                    with ThreadPoolExecutor(max_workers=cfg["download_workers"]) as pool:
                        results = list(pool.map(one, chunk))
                    batch = []
                    for p, dest in results:
                        if dest is None:
                            record_missing(p["dicom_id"], "download_failed_or_404")
                            continue
                        with Image.open(dest) as im:
                            im.load()
                            batch.append((p["dicom_id"], im.copy()))
                        dest.unlink(missing_ok=True)
                    encode_batch(writer, batch)
                    writer.flush()
                    stats[(role, "download")] += len(batch)
                    log(f"{role}: downloaded+embedded {min(start + 64, len(to_download))}/{len(to_download)}")
            finally:
                net.close()
        writer.flush()
    summary = {f"{r}:{s}": n for (r, s), n in stats.items()}
    summary["missing_total"] = len(missing)
    log(summary)
    return summary


# ----------------------------------------------------------------------------- stage 4: text
def embed_text(cfg, roles=ALL_ROLES) -> None:
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    out = Path(cfg["root"]) / "text"
    out.mkdir(exist_ok=True)
    plan = read_plan(cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    check_runtime(cfg, device)
    tok = AutoTokenizer.from_pretrained(TEXT_MODEL, revision=TEXT_COMMIT)
    model = AutoModel.from_pretrained(TEXT_MODEL, revision=TEXT_COMMIT).to(device).eval()
    zpath = _meta(cfg) / REPORTS_ZIP
    local_zip = Path(cfg["scratch"]) / REPORTS_ZIP
    if not local_zip.exists():
        local_zip.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(zpath, local_zip)
    with zipfile.ZipFile(local_zip) as z:
        names = {Path(n).name: n for n in z.namelist() if n.endswith(".txt")}
        for role in roles:
            target = out / f"{role}.npz"
            if target.exists():
                continue
            studies = sorted({(p["subject_id"], p["study_id"]) for p in plan if p["role"] == role})
            contexts, found = [], []
            for s, st in studies:
                n = names.get(Path(report_relpath(s, st)).name)
                if n is None:
                    contexts.append("")
                    found.append(False)
                    continue
                contexts.append(context_only(z.read(n).decode("utf-8", errors="replace")))
                found.append(True)
            emb = np.zeros((len(studies), 768), np.float32)
            todo = [i for i, c in enumerate(contexts) if c.strip()]
            for start in range(0, len(todo), cfg["batch_size"]):
                ix = todo[start:start + cfg["batch_size"]]
                enc = tok([contexts[i] for i in ix], padding=True, truncation=True, max_length=MAX_TOKENS,
                          return_tensors="pt").to(device)
                with torch.inference_mode():
                    h = model(**enc).last_hidden_state
                    m = enc["attention_mask"].unsqueeze(-1)
                    emb[ix] = ((h * m).sum(1) / m.sum(1).clamp_min(1)).float().cpu().numpy()
            np.savez(target, subject_id=np.array([s for s, _ in studies], dtype="U16"),
                     study_id=np.array([st for _, st in studies], dtype="U16"), text=emb,
                     present=np.array([bool(c.strip()) for c in contexts]), report_found=np.array(found),
                     tokens=np.array([len(c.split()) for c in contexts], dtype=np.int32))
            log(f"{role}: {len(studies)} studies, history present {sum(bool(c.strip()) for c in contexts)}, "
                f"report missing {len(found) - sum(found)}")


# ----------------------------------------------------------------------------- stage 5: assemble
def assemble(cfg, roles=ALL_ROLES) -> dict:
    """arrays/<role>.npz (ids, view, bio, text, present, tokens) + arrays/<role>_thumbs.npy. No labels."""
    import numpy as np
    root = Path(cfg["root"])
    out = root / "arrays"
    out.mkdir(exist_ok=True)
    plan = read_plan(cfg)
    summary = {}
    for role in roles:
        rows = [p for p in plan if p["role"] == role]
        bio, thumbs = {}, {}
        for sp in sorted((root / "emb" / role).glob("shard_*.npz")):
            with np.load(sp, allow_pickle=False) as z:
                for i, d in enumerate(z["dicom_id"].tolist()):
                    bio[d] = z["bio"][i]
                    thumbs[d] = z["thumb"][i]
        with np.load(root / "text" / f"{role}.npz", allow_pickle=False) as t:
            tix = {st: i for i, st in enumerate(t["study_id"].tolist())}
            text, present, tokens = t["text"], t["present"], t["tokens"]
        keep = [p for p in rows if p["dicom_id"] in bio]
        n = len(keep)
        th = np.lib.format.open_memmap(out / f"{role}_thumbs.npy", mode="w+", dtype=np.uint8,
                                       shape=(n, THUMB_SIZE, THUMB_SIZE))
        for i, p in enumerate(keep):
            th[i] = thumbs[p["dicom_id"]]
        th.flush()
        ti = [tix[p["study_id"]] for p in keep]
        np.savez(out / f"{role}.npz",
                 subject_id=np.array([p["subject_id"] for p in keep], dtype="U16"),
                 study_id=np.array([p["study_id"] for p in keep], dtype="U16"),
                 dicom_id=np.array([p["dicom_id"] for p in keep], dtype="U64"),
                 view=np.array([p["view"] for p in keep], dtype="U4"),
                 bio=np.stack([bio[p["dicom_id"]] for p in keep]).astype("float32"),
                 text=text[ti], present=present[ti], tokens=tokens[ti])
        summary[role] = {"planned": len(rows), "assembled": n, "dropped_missing_image": len(rows) - n,
                         "patients": len({p["subject_id"] for p in keep}),
                         "history_present": int(present[ti].sum())}
    json_write(root / "assemble_summary.json", summary)
    log(json.dumps(summary, indent=1))
    return summary
