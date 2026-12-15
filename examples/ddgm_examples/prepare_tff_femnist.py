"""Download and validate the official TensorFlow Federated FEMNIST archive."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from examples.ddgm_examples.tff_femnist import (
    TFF_FEMNIST_TEST_FILE,
    TFF_FEMNIST_TRAIN_FILE,
    validate_tff_femnist_data,
)


ARCHIVE_URL = "https://storage.googleapis.com/tff-datasets-public/fed_emnist.tar.bz2"
ARCHIVE_SHA256 = "fe1ed5a502cea3a952eb105920bff8cffb32836b5173cb18a57a32c3606f3ea0"
ARCHIVE_NAME = "fed_emnist.tar.bz2"
EXPECTED_ARCHIVE_MEMBERS = {TFF_FEMNIST_TRAIN_FILE, TFF_FEMNIST_TEST_FILE}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        while chunk := input_file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _download_archive(archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = archive_path.with_suffix(".part")
    print(f"Downloading official TFF FEMNIST archive from {ARCHIVE_URL}")
    try:
        with urllib.request.urlopen(ARCHIVE_URL, timeout=60) as response, temporary_path.open("wb") as output_file:
            shutil.copyfileobj(response, output_file, length=1024 * 1024)
        observed_hash = _sha256(temporary_path)
        if observed_hash != ARCHIVE_SHA256:
            raise ValueError(f"Archive SHA-256 mismatch: expected {ARCHIVE_SHA256}, found {observed_hash}")
        temporary_path.replace(archive_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _extract_archive(archive_path: Path, data_path: Path) -> None:
    with tarfile.open(archive_path, mode="r:bz2") as archive:
        members = archive.getmembers()
        member_names = {member.name for member in members}
        if member_names != EXPECTED_ARCHIVE_MEMBERS:
            raise ValueError(f"Unexpected archive members: {sorted(member_names)}")
        if any(not member.isfile() or Path(member.name).name != member.name for member in members):
            raise ValueError("TFF FEMNIST archive must contain only two regular top-level files")

        with tempfile.TemporaryDirectory(prefix="tff-femnist-", dir=data_path.parent) as temporary_directory:
            extraction_path = Path(temporary_directory)
            # Member names and types were strictly validated above, including rejection of nested paths and links.
            archive.extractall(extraction_path)
            for member_name in EXPECTED_ARCHIVE_MEMBERS:
                (extraction_path / member_name).replace(data_path / member_name)


def prepare_tff_femnist(data_path: Path, *, validate_only: bool = False) -> None:
    """Prepare an exact local copy of the official TFF FEMNIST train/test pair."""
    data_path.mkdir(parents=True, exist_ok=True)
    train_path = data_path / TFF_FEMNIST_TRAIN_FILE
    test_path = data_path / TFF_FEMNIST_TEST_FILE
    if not train_path.is_file() or not test_path.is_file():
        if validate_only:
            raise FileNotFoundError(
                f"Official TFF FEMNIST files are absent from {data_path}; run this module without --validate-only"
            )
        archive_path = data_path / ARCHIVE_NAME
        if archive_path.is_file():
            observed_hash = _sha256(archive_path)
            if observed_hash != ARCHIVE_SHA256:
                raise ValueError(f"Cached archive SHA-256 mismatch: expected {ARCHIVE_SHA256}, found {observed_hash}")
        else:
            _download_archive(archive_path)
        _extract_archive(archive_path, data_path)

    statistics = validate_tff_femnist_data(data_path)
    print(
        "Validated official TFF FEMNIST: "
        f"clients={statistics.num_clients}, train_examples={statistics.num_train_examples}, "
        f"test_examples={statistics.num_test_examples}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data_path",
        type=Path,
        default=Path("examples/datasets/tff_femnist"),
        help="Directory in which the two official HDF5 files should be stored",
    )
    parser.add_argument("--validate-only", action="store_true", help="Validate existing files without downloading")
    arguments = parser.parse_args()
    prepare_tff_femnist(arguments.data_path, validate_only=arguments.validate_only)
