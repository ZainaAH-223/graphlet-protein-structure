"""Download every file listed in metadata/sources.tsv and check/record its sha256.

Run from the project folder:  pixi run download
"""
import csv
import hashlib
import time
import urllib.error
import urllib.request
from pathlib import Path

SOURCES = Path("metadata/sources.tsv")

TRIES = 5   # a large file from a busy server sometimes arrives cut off; try again before failing


def fetch(url, tmp):
    """Download url to tmp; retry on a cut-off transfer or a network error."""
    for attempt in range(1, TRIES + 1):
        try:
            urllib.request.urlretrieve(url, tmp)
            return
        except (urllib.error.ContentTooShortError, urllib.error.URLError, ConnectionError, TimeoutError) as err:
            if attempt == TRIES:
                raise
            wait = 30 * attempt
            print(f"    {type(err).__name__}; retrying in {wait} s ({attempt}/{TRIES})", flush=True)
            time.sleep(wait)
CHECKSUMS = Path("metadata/checksums.sha256")

# checksums from earlier runs (file -> sha256)
known = {}
if CHECKSUMS.exists():
    for line in CHECKSUMS.read_text().splitlines():
        if line.strip():
            sha, name = line.split()
            known[name] = sha

with SOURCES.open() as f:
    for row in csv.DictReader(f, delimiter="\t"):
        path = Path(row["file"])
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            print(f"downloading {path}")
            tmp = path.with_name(path.name + ".part")   # only complete downloads get the real name
            fetch(row["url"], tmp)
            tmp.rename(path)
        h = hashlib.sha256()
        with path.open("rb") as fh:                      # chunked: works for large files
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        sha = h.hexdigest()
        name = path.as_posix()
        if name in known and known[name] != sha:
            raise SystemExit(f"checksum mismatch: {name} (file changed since it was recorded)")
        known[name] = sha

CHECKSUMS.write_text("".join(f"{sha}  {name}\n" for name, sha in sorted(known.items())))
print(f"{len(known)} files OK, checksums in {CHECKSUMS}")
