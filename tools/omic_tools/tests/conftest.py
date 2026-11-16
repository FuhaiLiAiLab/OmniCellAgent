"""Shared test setup for the omic tool."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


@pytest.fixture(autouse=True)
def omnicelltosg_source(monkeypatch):
    """Tests read the OmniCellTOSG source whatever the local configs/paths.yaml says: they
    build small OmniCellTOSG folders, which a configured external.oca_release_root would bypass."""
    import oca_metacell_loader

    monkeypatch.setattr(oca_metacell_loader, "release_root", lambda: None)
