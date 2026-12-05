"""Fetch and verify the fixed upstream artifacts used for extraction."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import urllib.request
import zipfile

ROOT = Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6"))
MODEL = "m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025"
ARCHIVE_SHA = "fd193ae591720df7f1e27ed728ce127e0309b8bd427f0f4b3e5cd17d7ee5e1e1"
M2D_REV = "3d0c4de9447c404a8d3f9f37e04f53bc902e09b3"
BERT_REV = "86b5e0934494bd15c9632b12f734a8a67f723594"
BERT = ROOT / "models" / f"bert-base-uncased-{BERT_REV}"
PORTABLE = ROOT / "cache" / M2D_REV / "portable_m2d.py"
CHECKPOINT = ROOT / "models" / MODEL / "checkpoint-30.pth"
RECEIPT = ROOT / "manifests" / "m2d2025_weights.json"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def small_file(url, path, git_blob):
    data = urllib.request.urlopen(url, timeout=60).read()
    prefix = f"blob {len(data)}\0".encode()
    if hashlib.sha1(prefix + data).hexdigest() != git_blob:
        raise ValueError(f"Git blob mismatch for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def main():
    small_file(f"https://raw.githubusercontent.com/nttcslab/m2d/{M2D_REV}/examples/portable_m2d.py",
               PORTABLE, "4f3145c4b0db6025cb43cc2fe7b5880dc13727b7")
    base = "https://huggingface.co/google-bert/bert-base-uncased"
    tree = json.load(urllib.request.urlopen(
        f"https://huggingface.co/api/models/google-bert/bert-base-uncased/tree/{BERT_REV}", timeout=60))
    blobs = {entry["path"]: entry["oid"] for entry in tree}
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt"):
        small_file(f"{base}/resolve/{BERT_REV}/{name}", BERT / name, blobs[name])
    zip_path = ROOT / "models" / "m2d2025_v050.zip"
    if not zip_path.exists():
        partial = zip_path.with_suffix(".zip.part")
        if not partial.exists() or partial.stat().st_size != 1469703420:
            subprocess.run(["curl.exe", "--fail", "-L", "--retry", "4", "-C", "-", "-o", str(partial),
                            f"https://github.com/nttcslab/m2d/releases/download/v0.5.0/{MODEL}.zip"], check=True)
        if sha(partial) != ARCHIVE_SHA:
            raise ValueError("release SHA-256 mismatch")
        os.replace(partial, zip_path)
    elif sha(zip_path) != ARCHIVE_SHA:
        raise ValueError("stored release SHA-256 mismatch")
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    tmp = CHECKPOINT.with_suffix(".part")
    with zipfile.ZipFile(zip_path) as z:
        matches = [m for m in z.namelist() if Path(m).name == CHECKPOINT.name]
        if len(matches) != 1:
            raise ValueError(matches)
        with z.open(matches[0]) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst, 4 << 20)
    os.replace(tmp, CHECKPOINT)
    files = [CHECKPOINT, PORTABLE, *sorted(BERT.glob("*"))]
    record = {"archive_sha256": ARCHIVE_SHA, "m2d_revision": M2D_REV, "bert_revision": BERT_REV,
              "sha256": {str(p): sha(p) for p in files}}
    temp = RECEIPT.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2), encoding="utf8")
    os.replace(temp, RECEIPT)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
