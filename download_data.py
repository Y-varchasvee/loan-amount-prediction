"""Download the Loan Prediction training CSV and verify it byte-for-byte.

The raw CSV is not committed to Git because its redistribution licence is
unclear. Run this script once to fetch it into data/loan_data.csv:

    python download_data.py
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "loan_data.csv"

DATASET_TITLE = "Loan Prediction (Analytics Vidhya practice problem 'Loan Prediction III') - training file"
ORIGINAL_FILENAME = "train_u6lujuX_CVtuZ9i.csv"
# File hosted by Analytics Vidhya's DataHack platform (the original publisher).
SOURCE_URL = "https://datahack-prod.s3.amazonaws.com/train_file/train_u6lujuX_CVtuZ9i.csv"
PROBLEM_PAGE_URL = "https://www.analyticsvidhya.com/datahack/contest/practice-problem-loan-prediction-iii/"
# Independent public GitHub copy; verified to be byte-identical (same SHA-256).
MIRROR_URL = "https://raw.githubusercontent.com/shrikant-temburwar/Loan-Prediction-Dataset/master/train.csv"
EXPECTED_SHA256 = "8c2cc67a13279ec746b15f76f14e8503154274ef7f221d2437033b4407c80ca8"


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, destination):
    with urllib.request.urlopen(url, timeout=60) as response:
        destination.write_bytes(response.read())


def main():
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DATA_PATH.exists() and sha256_of(DATA_PATH) == EXPECTED_SHA256:
        print(f"Dataset already present and verified: {DATA_PATH}")
        return 0

    temporary = DATA_PATH.with_suffix(".download")
    for url in [SOURCE_URL, MIRROR_URL]:
        try:
            print(f"Downloading {url} ...")
            download(url, temporary)
        except Exception as error:  # network problems, HTTP errors
            print(f"  failed: {error}")
            continue
        checksum = sha256_of(temporary)
        if checksum == EXPECTED_SHA256:
            temporary.replace(DATA_PATH)
            print(f"Saved and verified (SHA-256 {checksum}) -> {DATA_PATH}")
            return 0
        print(f"  checksum mismatch ({checksum}); file rejected.")
        temporary.unlink(missing_ok=True)

    print("Could not obtain a verified copy. See data/README.md for manual download steps.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
