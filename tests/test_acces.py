
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.recherche.search import SemanticSearch
from src.acces.permissions import get_user_groups


QUERY = "What is a short circuit defect?"


@pytest.fixture(scope="module")
def engine():
    return SemanticSearch()


# Test 1 : utilisateur autorise
def test_technicien_pcb(engine):

    results = engine.search(
        QUERY,
        "technicien_pcb"
    )

    assert len(results) > 0

    for result in results:
        assert "maintenance_pcb" in (
            result.payload["access_groups"]
        )


# Test 2 : utilisateur non autorise
def test_technicien_cablage(engine):

    results = engine.search(
        QUERY,
        "technicien_cablage"
    )

    for result in results:
        assert "maintenance_cablage" in (
            result.payload["access_groups"]
        )
        assert result.payload["filename"] != "boite-cart.pdf"


# Test 3 : responsable autorise
def test_responsable(engine):

    results = engine.search(
        QUERY,
        "responsable"
    )

    assert len(results) > 0

    assert any(
        r.payload["filename"] == "boite-cart.pdf"
        for r in results
    )


# Test 4 : utilisateur inconnu
def test_utilisateur_inconnu(engine):

    with pytest.raises(PermissionError):

        engine.search(
            QUERY,
            "inconnu"
        )


# Test 5 : verification des groupes
def test_groupes_utilisateurs():

    assert get_user_groups(
        "technicien_pcb"
    ) == ["maintenance_pcb"]

    assert get_user_groups(
        "technicien_cablage"
    ) == ["maintenance_cablage"]

    assert set(
        get_user_groups("responsable")
    ) == {
        "maintenance_pcb",
        "maintenance_cablage"
    }
