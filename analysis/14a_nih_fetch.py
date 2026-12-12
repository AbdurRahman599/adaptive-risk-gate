"""Step 14a: assemble the NIH ChestX-ray14 external test images (protocol Section 4.5).

Test cohort (registered): patients in the official test_list.txt, earliest PA/AP image per patient
(minimum Follow-up #, ties by Image Index). The exclusion of the earlier exploratory 6,000-patient
sample is applied later (step 14b), from that sample's own patient list; this script fetches the
superset.

Images are read from the local NIH zips where present, otherwise extracted member by member from the
remote zip by HTTP range requests (no full 4 GB download). Each member is CRC-checked by zipfile.

Source of zips and lists: Hugging Face mirror alkzar90/NIH-Chest-X-ray-dataset; the lists and the
Data_Entry file are checked against the official counts (112,120 images; 25,596 test; 2,797 test patients).

Usage:  python 14a_nih_fetch.py <nih folder>
Writes: <dir>/test_images/*.png, <dir>/nih_test_cohort.csv, <dir>/nih_fetch_manifest.json
"""
import csv
import hashlib
import io
import json
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE = "https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset/resolve/main/data/images/"
N_ZIPS = 12


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests, with a small read-ahead buffer."""

    def __init__(self, url, session, block=1 << 20):
        self.url, self.s, self.block = url, session, block
        r = session.head(url, allow_redirects=True, timeout=60)
        r.raise_for_status()
        self.size = int(r.headers["content-length"])
        self.url = r.url                      # follow the CDN redirect once
        self.pos, self.buf_start, self.buf = 0, 0, b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _get(self, start, end):
        for attempt in range(5):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=(30, 120))
                if r.status_code == 206 and len(r.content) == end - start + 1:
                    return r.content
                raise ValueError(f"bad range response {r.status_code} len {len(r.content)}")
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 * (attempt + 1))

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        off = self.pos - self.buf_start
        if not (0 <= off and off + n <= len(self.buf)):
            self.buf_start = self.pos
            self.buf = self._get(self.pos, min(self.size, self.pos + max(n, self.block)) - 1)
            off = 0
        out = self.buf[off:off + n]
        self.pos += n
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def cohort(root: Path):
    rows = list(csv.DictReader(open(root / "Data_Entry_2017_v2020.csv", encoding="utf-8")))
    test = set((root / "test_list.txt").read_text().split())
    tv = set((root / "train_val_list.txt").read_text().split())
    assert len(rows) == 112120 and len(test) == 25596 and not (test & tv), "unexpected NIH lists"
    first = {}
    for r in rows:
        if r["Image Index"] not in test or r["View Position"] not in ("PA", "AP"):
            continue
        key = (int(r["Follow-up #"]), r["Image Index"])
        p = r["Patient ID"]
        if p not in first or key < first[p][0]:
            first[p] = (key, r)
    assert len(first) == 2797, len(first)
    return [first[p][1] for p in sorted(first, key=int)]


def main(root):
    root = Path(root)
    out = root / "test_images"
    out.mkdir(exist_ok=True)
    chosen = cohort(root)
    with open(root / "nih_test_cohort.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(chosen[0].keys()))
        w.writeheader()
        w.writerows(chosen)
    need = {r["Image Index"] for r in chosen}
    have = {p.name for p in out.glob("*.png")}
    todo = need - have
    print(f"cohort {len(chosen)} patients; {len(have & need)} already extracted; {len(todo)} to fetch", flush=True)
    session = requests.Session()
    where = {}
    for i in range(1, N_ZIPS + 1):
        if not todo:
            break
        name = f"images_{i:03d}.zip"
        local = root / name
        src = open(local, "rb") if local.exists() and zipfile.is_zipfile(local) else HTTPRangeFile(BASE + name, session)
        with zipfile.ZipFile(src) as z:
            members = {Path(n).name: n for n in z.namelist() if n.endswith(".png")}
            hit = sorted(todo & set(members))
            print(f"{name} ({'local' if isinstance(src, io.BufferedReader) else 'remote'}): {len(hit)} cohort images", flush=True)
            for k, img in enumerate(hit, 1):
                data = z.read(members[img])           # CRC-checked by zipfile
                (out / img).write_bytes(data)
                where[img] = name
                todo.discard(img)
                if k % 200 == 0:
                    print(f"  {k}/{len(hit)}", flush=True)
        src.close()
    assert not todo, f"{len(todo)} cohort images not found in any zip"
    manifest = {"source": "huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset",
                "lists_sha256": {f: hashlib.sha256((root / f).read_bytes()).hexdigest()
                                 for f in ("test_list.txt", "train_val_list.txt", "Data_Entry_2017_v2020.csv")},
                "rule": "official test_list patients; earliest PA/AP image (min Follow-up #, ties by Image Index)",
                "n_patients": len(chosen),
                "images_sha256": {img: hashlib.sha256((out / img).read_bytes()).hexdigest() for img in sorted(need)}}
    (root / "nih_fetch_manifest.json").write_text(json.dumps(manifest, indent=1))
    print("done:", len(need), "images in", out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
