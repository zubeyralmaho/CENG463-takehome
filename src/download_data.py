"""Download the two public datasets used in the take-home and verify their checksums.

Datasets
--------
* UCI Bank Marketing (Moro et al., 2014), file ``bank-additional-full.csv``
  https://archive.ics.uci.edu/dataset/222/bank+marketing  (CC BY 4.0)
* California Housing (Pace & Barry, 1997; CSV version distributed with
  Geron, "Hands-On Machine Learning", which keeps the missing values and the
  categorical ``ocean_proximity`` column)
  https://github.com/ageron/handson-ml2/tree/master/datasets/housing

Usage: ``python src/download_data.py`` (idempotent; skips files that already
exist and match the expected SHA-256).
"""

from __future__ import annotations

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

BANK_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
HOUSING_URL = (
    "https://raw.githubusercontent.com/ageron/handson-ml2/master/"
    "datasets/housing/housing.csv"
)

# SHA-256 of the files as downloaded on 2026-11-28.
EXPECTED_SHA256 = {
    "bank/bank-additional-full.csv": "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8",
    "housing/housing.csv": "8a3727f4cf54ac1a327f69b1d5b4db54c5834ea81c6e4efc0d163300022a685e",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def get_bank() -> Path:
    out = RAW / "bank" / "bank-additional-full.csv"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    outer = zipfile.ZipFile(io.BytesIO(fetch(BANK_URL)))
    # The UCI archive nests the files: bank+marketing.zip -> bank-additional.zip
    inner_name = next(n for n in outer.namelist() if n.endswith("bank-additional.zip"))
    inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
    member = next(n for n in inner.namelist() if n.endswith("bank-additional-full.csv"))
    out.write_bytes(inner.read(member))
    return out


def get_housing() -> Path:
    out = RAW / "housing" / "housing.csv"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(fetch(HOUSING_URL))
    return out


def main() -> int:
    ok = True
    for path in (get_bank(), get_housing()):
        rel = path.relative_to(RAW).as_posix()
        digest = sha256(path)
        expected = EXPECTED_SHA256.get(rel)
        status = "OK" if expected in (None, digest) else "MISMATCH"
        ok &= status == "OK"
        print(f"{rel:35s} {path.stat().st_size:>10,d} B  sha256={digest}  [{status}]")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
