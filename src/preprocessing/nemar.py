"""Download a NEMAR dataset version and verify it against the published manifest.

    uv run python -m src.preprocessing.nemar            # all four datasets (7 GB)

Each manifest entry has a SHA-256 or a git blob hash. A file that does not match is deleted and the run fails.
"""

import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSIONS = {"nm000113": "v1.0.0", "nm000174": "v1.1.0", "nm000258": "v1.0.4", "nm000139": "v1.0.3"}


def checksum(path, algorithm):
    data = path.read_bytes()
    if algorithm == "git":
        return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    return hashlib.new(algorithm, data).hexdigest()


def fetch(folder, entry):
    path = (folder / entry["path"]).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError(f"unsafe path in manifest: {entry['path']}")
    for _ in range(4):
        if path.exists() and checksum(path, entry["checksum_algorithm"]) == entry["checksum"]:
            path.chmod(0o444)
            return
        path.unlink(missing_ok=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(entry["bytes_url"], timeout=120) as r:
                path.write_bytes(r.read())
        except OSError as error:
            last = error
        else:
            last = "checksum mismatch"
    path.unlink(missing_ok=True)
    raise RuntimeError(f"{entry['path']}: {last}")


def main():
    for name in sys.argv[1:] or VERSIONS:
        folder = ROOT / "data/raw" / name
        folder.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"https://data.nemar.org/{name}/{VERSIONS[name]}/manifest.json", timeout=60) as r:
            entries = json.load(r)
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda e: fetch(folder, e), entries))
        sums = "".join(f"{e['checksum_algorithm']}  {e['checksum']}  {e['path']}\n" for e in sorted(entries, key=lambda e: e["path"]))
        Path(__file__).with_name(f"{name}_checksums.txt").write_text(sums)
        print(name, VERSIONS[name], len(entries), "files verified")


if __name__ == "__main__":
    main()
