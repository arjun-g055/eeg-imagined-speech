"""Download the parts of OpenNeuro ds003626 this project uses, and verify them.

    uv run python -m src.preprocessing.download            # everything (19.9 GB)
    uv run python -m src.preprocessing.download sub-01     # only paths containing "sub-01", plus the top-level text files

Interrupted files continue where they stopped. A file is accepted only if its MD5 equals the ETag that the bucket
publishes. SHA-256 sums are then written to data/raw/ds003626/SHA256SUMS and src/preprocessing/ds003626_sha256.txt.
"""

import hashlib
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/ds003626"
PARTIAL = ROOT / "data/tmp/download"
COMMITTED_SUMS = Path(__file__).with_name("ds003626_sha256.txt")
BUCKET = "https://s3.amazonaws.com/openneuro.org/"
PREFIX = "ds003626/"
TOP_LEVEL = ("README", "CHANGES", "dataset_description.json")
WANTED = re.compile(r"_eeg\.bdf$|_events\.dat$|_report\.pkl$")
CONNECTIONS = 6


def list_bucket():
    """[(path below ds003626/, size, md5)] for every object in the dataset."""
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    query, found = {"list-type": "2", "prefix": PREFIX}, []
    while True:
        with urllib.request.urlopen(BUCKET + "?" + urllib.parse.urlencode(query), timeout=60) as r:
            page = ET.fromstring(r.read())
        for c in page.findall("s:Contents", ns):
            key, size, etag = (c.findtext(f"s:{t}", None, ns) for t in ("Key", "Size", "ETag"))
            found.append((key.removeprefix(PREFIX), int(size), etag.strip('"')))
        token = page.findtext("s:NextContinuationToken", None, ns)
        if not token:
            return found
        query["continuation-token"] = token


def digest(path, algorithm):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def fetch(name, size, etag, attempts=8):
    target = RAW / name
    if target.exists() and target.stat().st_size == size:
        return  # it was verified before it was moved here
    part = PARTIAL / name.replace("/", "__")
    for attempt in range(attempts):
        have = part.stat().st_size if part.exists() else 0
        if have < size:
            request = urllib.request.Request(
                BUCKET + urllib.parse.quote(PREFIX + name), headers={"Range": f"bytes={have}-"}
            )
            try:
                with (
                    urllib.request.urlopen(request, timeout=60) as r,
                    open(part, "ab" if r.status == 206 else "wb") as f,
                ):
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
            except OSError as error:  # URLError, timeouts and resets are all OSError
                print(f"retry {attempt + 1} {name}: {error}", flush=True)
                time.sleep(2**attempt)
            if not part.exists() or part.stat().st_size < size:
                continue  # dropped connection: resume, do not discard what arrived
        if "-" in etag:
            print(f"no MD5 published (multipart upload), only the size was checked: {name}", flush=True)
            good = part.stat().st_size == size
        else:
            good = digest(part, "md5") == etag
        if good:
            target.parent.mkdir(parents=True, exist_ok=True)
            part.rename(target)
            target.chmod(0o444)
            print(f"ok {size / 1e6:8.1f} MB  {name}", flush=True)
            return
        print(f"checksum mismatch, starting again: {name}", flush=True)
        part.unlink()
    raise RuntimeError(f"could not download {name}")


def write_sums():
    files = sorted(p for p in RAW.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    with ThreadPoolExecutor(4) as pool:
        sums = list(pool.map(lambda p: digest(p, "sha256"), files))
    text = "".join(f"{s}  {p.relative_to(RAW)}\n" for s, p in zip(sums, files))
    COMMITTED_SUMS.write_text(text)
    (RAW / "SHA256SUMS").write_text(text)
    print(f"{len(files)} files in SHA256SUMS")


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    PARTIAL.mkdir(parents=True, exist_ok=True)
    jobs = [(n, s, e) for n, s, e in list_bucket() if n in TOP_LEVEL or (WANTED.search(n) and only in n)]
    print(f"{len(jobs)} files, {sum(s for _, s, _ in jobs) / 1e9:.1f} GB", flush=True)
    with ThreadPoolExecutor(CONNECTIONS) as pool:
        list(pool.map(lambda job: fetch(*job), jobs))
    write_sums()


if __name__ == "__main__":
    main()
