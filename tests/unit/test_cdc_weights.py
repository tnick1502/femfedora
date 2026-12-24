"""An existing export or partial download must never be silently replaced or loaded."""

import pytest

from src.inference.cdc_weights import DIGESTS, PTB, checked_bytes
from tools.restore_cdc_models import restore


@pytest.mark.parametrize("name", DIGESTS)
def test_reject_modified_export(tmp_path, name):
    path = tmp_path / name
    path.parent.mkdir(parents=True)
    path.write_bytes(b"unexpected data")
    with pytest.raises(ValueError, match="Unverified CDC artifact"):
        checked_bytes(name, tmp_path)


def test_refuse_to_overwrite_an_experiment(tmp_path):
    path = tmp_path / PTB
    path.parent.mkdir(parents=True)
    path.write_bytes(b"another model")
    with pytest.raises(ValueError, match="Unverified CDC artifact"):
        restore(tmp_path, tmp_path)
    assert path.read_bytes() == b"another model"


def test_invalid_git_blob_leaves_no_partial_files(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.restore_cdc_models.subprocess.check_output", lambda *args: b"bad")
    with pytest.raises(ValueError, match="Digest mismatch"):
        restore(tmp_path, tmp_path)
    assert not list(tmp_path.iterdir())
