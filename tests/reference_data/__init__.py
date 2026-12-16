"""
Reference data for the real-tool regression checks, fetched and verified.

The derived volumes of a reference subject are assets on a dedicated test-data
release tag, never files in the repository. :func:`fetch` downloads one into a
local cache and checks it against the SHA-256 committed here, so a golden is
tied to exactly the bytes it was made from. Changed data means a new tag and a
new digest, never an overwritten asset.

Standard library only. The cache is ``$DTI_ALPS_TEST_DATA`` when set, else
``dti-alps-test-data`` under ``$XDG_CACHE_HOME`` (``~/.cache``).
"""

import hashlib
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

RELEASES_URL = "https://github.com/rmoskwa/Automated-ALPS-App/releases/download"
CACHE_ENV = "DTI_ALPS_TEST_DATA"
_CHUNK = 1 << 20


class ChecksumMismatch(Exception):
    """A downloaded asset is not the bytes its committed SHA-256 names."""


@dataclass(frozen=True)
class Asset:
    """One file on a test-data release tag, pinned by its SHA-256."""

    name: str
    tag: str
    sha256: str
    # Where the bytes come from; empty means the asset's place on the release tag.
    url: str = ""

    @property
    def source(self) -> str:
        return self.url or f"{RELEASES_URL}/{self.tag}/{self.name}"


# The golden run's reference subject: THP0001 of OpenNeuro ds000206, as the
# fitted-maps folder derive_thp0001.py writes.
THP0001_FITTED_MAPS = Asset(
    name="thp0001-fitted-maps.tar.gz",
    tag="test-data-v1",
    sha256="d34f0d669391106ea86b6951a6ca01a34cb2888d8c8b6cc31ca07f4e500c630e",
)

# The smoke run's reference subject: sub-01, ses-01 of OpenNeuro ds008695, as
# the small raw subject folder derive_ds008695.py writes.
DS008695_SMOKE_SUBJECT = Asset(
    name="ds008695-smoke-subject.tar.gz",
    tag="test-data-v1",
    sha256="e8a3b49478b78f22cfbc6ae54140c155d5c8fb1f968dd3192ef9165946e544fe",
)


def cache_root() -> Path:
    """The directory assets are cached in."""
    if os.environ.get(CACHE_ENV):
        return Path(os.environ[CACHE_ENV])
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "dti-alps-test-data"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(asset: Asset, cache_dir: Path | None = None) -> Path:
    """
    Return the cached copy of ``asset``, downloading it first when needed.

    A cached file is used only while it still has the committed digest; one
    that does not is downloaded again. A download is verified before it enters
    the cache, so the cache never holds bytes under a digest they do not have.

    Raises
    ------
    ChecksumMismatch
        The downloaded bytes do not have the committed SHA-256.
    OSError
        The download failed (``urllib.error.URLError`` is one).
    """
    target = Path(cache_dir or cache_root()) / asset.tag / asset.name
    if target.is_file() and sha256_of(target) == asset.sha256:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    handle, partial = tempfile.mkstemp(dir=target.parent, prefix=f".{asset.name}.")
    try:
        with os.fdopen(handle, "wb") as out, urllib.request.urlopen(asset.source) as response:
            shutil.copyfileobj(response, out, _CHUNK)
        found = sha256_of(Path(partial))
        if found != asset.sha256:
            raise ChecksumMismatch(
                f"{asset.name} from {asset.source} has SHA-256 {found}; "
                f"the committed digest is {asset.sha256}"
            )
        os.replace(partial, target)
    finally:
        if os.path.exists(partial):
            os.remove(partial)
    return target
