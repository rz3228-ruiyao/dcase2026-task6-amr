"""Check (or, for the maintainer, write) the SHA-256 manifest of the data release.

  python tools/verify_data.py verify DATA_ROOT [docs/data_v1.sha256]   every listed file present and identical; extra files reported
  python tools/verify_data.py make   DATA_ROOT  docs/data_v1.sha256     (maintainer) hash every file under DATA_ROOT

Manifest format: one line per file, "<sha256>  <path relative to DATA_ROOT, forward slashes>", sorted by path.
"""
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent.parent / "docs" / "data_v1.sha256"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def files(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def make(root, out):
    rel = files(root)
    with ThreadPoolExecutor(8) as pool:
        digests = list(pool.map(lambda r: sha(root / r), rel))
    out.write_text("".join(f"{d}  {r}\n" for d, r in zip(digests, rel)), encoding="utf8", newline="\n")
    print(f"{len(rel)} files -> {out}")


def verify(root, manifest):
    want = dict(line.rstrip("\n").split("  ", 1)[::-1] for line in manifest.read_text(encoding="utf8").splitlines() if line)
    missing = [r for r in want if not (root / r).is_file()]
    present = [r for r in want if r not in set(missing)]
    with ThreadPoolExecutor(8) as pool:
        bad = [r for r, d in zip(present, pool.map(lambda r: sha(root / r), present)) if d != want[r]]
    extra = sorted(set(files(root)) - set(want))
    print(f"{len(want)} files listed: {len(present) - len(bad)} OK, {len(missing)} missing, {len(bad)} different; {len(extra)} not listed")
    for tag, items in (("MISSING", missing), ("DIFFERENT", bad), ("EXTRA", extra)):
        for r in items[:20]:
            print(tag, r)
    return not missing and not bad


if __name__ == "__main__":
    mode, root = sys.argv[1], Path(sys.argv[2])
    target = Path(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT
    if mode == "make":
        make(root, target)
    else:
        sys.exit(0 if verify(root, target) else 1)
