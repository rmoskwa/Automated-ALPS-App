"""
The reference-data helper: fetch a release asset into a cache, pinned by SHA-256.

Nothing here touches the network: an asset is pointed at a ``file://`` URL.
"""

import hashlib

import pytest

from tests.reference_data import Asset, ChecksumMismatch, fetch


def asset_for(source, content: bytes | None = None) -> Asset:
    """An asset served from ``source``, pinned to ``content`` (default: what is there)."""
    pinned = source.read_bytes() if content is None else content
    return Asset(
        name=source.name,
        tag="test-data-v0",
        sha256=hashlib.sha256(pinned).hexdigest(),
        url=source.as_uri(),
    )


@pytest.fixture
def served(tmp_path):
    source = tmp_path / "served" / "maps.tar.gz"
    source.parent.mkdir()
    source.write_bytes(b"the published bytes")
    return source


def test_a_checksum_mismatch_is_an_error_that_names_both_digests(tmp_path, served):
    asset = asset_for(served, content=b"the bytes the golden was made from")

    with pytest.raises(ChecksumMismatch) as raised:
        fetch(asset, cache_dir=tmp_path / "cache")

    assert asset.sha256 in str(raised.value)
    assert hashlib.sha256(served.read_bytes()).hexdigest() in str(raised.value)


def test_a_mismatched_download_leaves_nothing_in_the_cache(tmp_path, served):
    cache = tmp_path / "cache"

    with pytest.raises(ChecksumMismatch):
        fetch(asset_for(served, content=b"other bytes"), cache_dir=cache)

    assert not [path for path in cache.rglob("*") if path.is_file()]


def test_a_verified_download_lands_in_the_cache_under_its_tag(tmp_path, served):
    cached = fetch(asset_for(served), cache_dir=tmp_path / "cache")

    assert cached == tmp_path / "cache" / "test-data-v0" / "maps.tar.gz"
    assert cached.read_bytes() == b"the published bytes"


def test_a_cached_asset_is_returned_without_a_download(tmp_path, served):
    asset = asset_for(served)
    fetch(asset, cache_dir=tmp_path / "cache")
    served.unlink()

    assert fetch(asset, cache_dir=tmp_path / "cache").read_bytes() == b"the published bytes"


def test_a_cached_file_with_the_wrong_digest_is_downloaded_again(tmp_path, served):
    asset = asset_for(served)
    cached = fetch(asset, cache_dir=tmp_path / "cache")
    cached.write_bytes(b"truncated")

    assert fetch(asset, cache_dir=tmp_path / "cache").read_bytes() == b"the published bytes"


def test_the_cache_directory_follows_the_environment(tmp_path, served, monkeypatch):
    monkeypatch.setenv("DTI_ALPS_TEST_DATA", str(tmp_path / "elsewhere"))

    assert fetch(asset_for(served)).parent.parent == tmp_path / "elsewhere"


def test_an_asset_defaults_to_its_place_on_the_release_tag():
    asset = Asset(name="maps.tar.gz", tag="test-data-v9", sha256="0" * 64)

    assert asset.source == (
        "https://github.com/rmoskwa/Automated-ALPS-App/releases/download/test-data-v9/maps.tar.gz"
    )
