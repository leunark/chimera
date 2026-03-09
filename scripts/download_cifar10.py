"""
Download and unpack the official CIFAR-10 "python version" dataset into ./data/.

Expected output files:
  data/data_batch_{1..5}
  data/test_batch
  data/batches.meta

This matches `util.load_cifar10_batch` and `runner.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Optional, Tuple


CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
# Official checksum(s) published by the dataset authors.
# The canonical CIFAR-10 page publishes MD5; we also include SHA256 as a convenience.
CIFAR10_MD5 = "c58f30108f718f92721af3b95e74349a"
CIFAR10_SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
ARCHIVE_NAME = "cifar-10-python.tar.gz"
TOP_DIR = "cifar-10-batches-py"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()  # noqa: S324 - used only for published dataset integrity check
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)

    last_pct = {"value": -1}

    def reporthook(block_count: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = block_count * block_size
        pct_int = int(min(100.0, 100.0 * downloaded / total_size))
        if pct_int != last_pct["value"]:
            last_pct["value"] = pct_int
            sys.stderr.write(f"\rDownloading: {pct_int:3d}%")
            sys.stderr.flush()

    urllib.request.urlretrieve(url, dest, reporthook=reporthook)
    sys.stderr.write("\n")


def unpack(archive_path: Path, extract_dir: Path) -> Path:
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tf:
        # Safe extraction: ensure no member escapes extract_dir (path traversal).
        extract_root = extract_dir.resolve()
        members = tf.getmembers()
        for member in members:
            member_path = (extract_dir / member.name).resolve()
            if extract_root not in member_path.parents and member_path != extract_root:
                raise RuntimeError(f"Refusing to extract suspicious member: {member.name}")
        try:
            tf.extractall(extract_dir, filter="data")
        except TypeError:
            tf.extractall(extract_dir)
    extracted_root = extract_dir / TOP_DIR
    if not extracted_root.exists():
        raise RuntimeError(f"Expected {TOP_DIR}/ in archive, found: {list(extract_dir.iterdir())}")
    return extracted_root


def copy_batches(src_root: Path, dest_data: Path) -> Tuple[int, int]:
    expected = [*(f"data_batch_{i}" for i in range(1, 6)), "test_batch", "batches.meta"]
    dest_data.mkdir(parents=True, exist_ok=True)

    copied = 0
    missing = 0
    for name in expected:
        src = src_root / name
        if not src.exists():
            missing += 1
            continue
        shutil.copy2(src, dest_data / name)
        copied += 1
    return copied, missing


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download the official CIFAR-10 (python version) batches into ./data/."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Destination directory for CIFAR-10 batches (default: ./data).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing batch files in the destination directory.",
    )
    parser.add_argument(
        "--keep-archive",
        action="store_true",
        help="Keep the downloaded tar.gz next to the extracted data.",
    )
    args = parser.parse_args(argv)

    data_dir: Path = args.data_dir
    marker = data_dir / "data_batch_1"
    if marker.exists() and not args.force:
        print(f"Refusing to overwrite existing {marker}. Use --force to replace.", file=sys.stderr)
        return 2

    data_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="cifar10_") as tmp:
        tmp_dir = Path(tmp)
        archive_path = tmp_dir / ARCHIVE_NAME

        print(f"Downloading {CIFAR10_URL} ...", file=sys.stderr)
        download(CIFAR10_URL, archive_path)

        print("Verifying checksums ...", file=sys.stderr)
        md5 = md5_file(archive_path)
        if md5.lower() != CIFAR10_MD5.lower():
            raise RuntimeError(f"MD5 mismatch: got {md5}, expected {CIFAR10_MD5}")
        sha256 = sha256_file(archive_path)
        if sha256.lower() != CIFAR10_SHA256.lower():
            raise RuntimeError(f"SHA256 mismatch: got {sha256}, expected {CIFAR10_SHA256}")

        print("Extracting ...", file=sys.stderr)
        extracted_root = unpack(archive_path, tmp_dir / "extract")

        print(f"Copying batch files into {data_dir}/ ...", file=sys.stderr)
        copied, missing = copy_batches(extracted_root, data_dir)
        if missing:
            raise RuntimeError(f"Missing {missing} expected files under {extracted_root}")

        if args.keep_archive:
            kept = data_dir / ARCHIVE_NAME
            shutil.copy2(archive_path, kept)
            print(f"Kept archive at {kept}", file=sys.stderr)

    print(f"Done. Wrote {copied} files to {data_dir}/", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
