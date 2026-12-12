"""Step 14b: embed the NIH external test images with the pinned BiomedCLIP encoder (protocol Section 4.5).

Uses r1_fetch_embed.ImageEncoder unchanged: same pinned weights (hash-checked), same open_clip preprocessing,
float32 with TF32 disabled. The library versions must equal MIMIC's encoder_runtime.json (copied into <dir>);
ImageEncoder refuses otherwise. Labels are not read here.

Usage:  python 14b_nih_embed.py <nih folder>
Needs:  <dir>/nih_test_cohort.csv and <dir>/test_images/ (step 14a), <dir>/encoder_runtime.json (from MyDrive/arg_r1)
Writes: <dir>/nih_test_embeddings.npz  (image_index, patient_id, emb[n,512]) and nih_embed_manifest.json
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_fetch_embed as R  # noqa: E402
from r1_common import sha256_file  # noqa: E402

BATCH = 32


def main(root):
    from PIL import Image
    root = Path(root)
    assert (root / "encoder_runtime.json").exists(), "copy MyDrive/arg_r1/encoder_runtime.json into " + str(root)
    rows = list(csv.DictReader(open(root / "nih_test_cohort.csv", encoding="utf-8")))
    # Same release required; only the build tag (+cu130 vs +cpu) may differ: Section 4.5 places external
    # embedding on CPU. Anything else is refused.
    want = json.loads((root / "encoder_runtime.json").read_text())
    now = R.runtime_info("cpu")
    base = lambda v: v.split("+")[0]
    diff = {k: (want[k], now[k]) for k in ("torch", "open_clip", "transformers") if base(want[k]) != base(now[k])}
    if diff:
        raise RuntimeError(f"library versions differ from encoder_runtime.json: {diff}")
    build_diff = {k: (want[k], now[k]) for k in ("torch", "open_clip", "transformers") if want[k] != now[k]}
    cfg = {"root": str(root), "scratch": str(root / "_scratch"), "allow_runtime_change": bool(build_diff)}
    enc = R.ImageEncoder(cfg)
    ids, pids, embs = [], [], []
    for k in range(0, len(rows), BATCH):
        chunk = rows[k:k + BATCH]
        ims = [Image.open(root / "test_images" / r["Image Index"]) for r in chunk]
        try:
            embs.append(enc(ims))
        finally:
            for im in ims:
                im.close()
        ids += [r["Image Index"] for r in chunk]
        pids += [int(r["Patient ID"]) for r in chunk]
        if (k // BATCH) % 10 == 0:
            R.log(f"{k + len(chunk)}/{len(rows)}")
    out = root / "nih_test_embeddings.npz"
    np.savez(out, image_index=np.array(ids), patient_id=np.array(pids), emb=np.concatenate(embs).astype(np.float32))
    (root / "nih_embed_manifest.json").write_text(json.dumps({
        "runtime": R.runtime_info(enc.device), "mimic_runtime": want, "build_tag_difference": build_diff,
        "biomedclip_commit": R.BIOMEDCLIP_COMMIT,
        "n": len(ids), "embeddings_sha256": sha256_file(out),
        "code_sha256": {f: sha256_file(Path(__file__).resolve().parent / f)
                        for f in ("14b_nih_embed.py", "r1_fetch_embed.py", "r1_common.py")}}, indent=1))
    R.log("done:", len(ids), "embeddings ->", out)


if __name__ == "__main__":
    main(sys.argv[1])
