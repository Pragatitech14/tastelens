"""Download the public Steam dataset and verify its integrity."""

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

_BASE_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/steam"
_CHUNK_BYTES = 1 << 20


class IntegrityError(RuntimeError):
    """Raised when a downloaded file does not match its expected checksum."""


@dataclass(frozen=True, slots=True)
class RemoteFile:
    """A dataset file with the checksum of the version this project was built on."""

    name: str
    sha256: str

    @property
    def url(self) -> str:
        """Full download URL."""
        return f"{_BASE_URL}/{self.name}"


REVIEWS_FILE = RemoteFile(
    "australian_user_reviews.json.gz",
    "a934bf74d8579bb25bc7bf24e652a87e2ccc91064e429a4cb4af5809178687a8",
)
GAMES_FILE = RemoteFile(
    "steam_games.json.gz",
    "20aaed0cbbb35a8a7e481b6941c18ad515c5808b5cf32767c163bcb36e3c7e0a",
)


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def download_dataset(raw_dir: Path) -> None:
    """Fetch any dataset file that is missing or does not match its checksum."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for remote in (REVIEWS_FILE, GAMES_FILE):
        target = raw_dir / remote.name
        if target.exists() and file_sha256(target) == remote.sha256:
            logger.info("%s is already present", remote.name)
            continue
        _download(remote, target)


def _download(remote: RemoteFile, target: Path) -> None:
    logger.info("Downloading %s", remote.url)
    partial = target.with_suffix(".part")
    try:
        with httpx.stream("GET", remote.url, follow_redirects=True, timeout=60) as response:
            response.raise_for_status()
            with partial.open("wb") as handle:
                for chunk in response.iter_bytes(_CHUNK_BYTES):
                    handle.write(chunk)
        if file_sha256(partial) != remote.sha256:
            raise IntegrityError(f"Checksum mismatch for {remote.name}")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
