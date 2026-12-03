
import pytest

from src.recherche.multimodal_search import MultimodalSearch
from src.acces.document_access import DocumentAccess


# ==========================================
# IDENTIFIANTS DES DOCUMENTS
# ==========================================

PCB_ID = "DOC-d1419d8b11c3a541"

CABLAGE_ID = "DOC-256ae306de394a6b"

SCAN_ID = "DOC-1cd26ed185c155e7"


# ==========================================
# DOCUMENTS AUTORISES PAR GROUPE
# ==========================================

PCB_DOCUMENTS = {
    PCB_ID,
    SCAN_ID
}

CABLAGE_DOCUMENTS = {
    CABLAGE_ID
}

ALL_DOCUMENTS = (
    PCB_DOCUMENTS | CABLAGE_DOCUMENTS
)


# ==========================================
# FIXTURES
# ==========================================

@pytest.fixture(scope="module")
def engine():
    return MultimodalSearch()


@pytest.fixture(scope="module")
def access():
    return DocumentAccess()


# ==========================================
# TESTS DE RECHERCHE ACL
# ==========================================

@pytest.mark.parametrize(
    "mode",
    ["texte", "visuel", "multimodal"]
)
def test_pcb_cannot_search_cablage(engine, mode):

    results = engine.search(
        username="technicien_pcb",
        query="WHD-YOLOv8n wire harness insulation",
        mode=mode,
        top_k=5
    )

    assert results

    assert all(
        r["document_id"] in PCB_DOCUMENTS
        for r in results
    )


@pytest.mark.parametrize(
    "mode",
    ["texte", "visuel", "multimodal"]
)
def test_cablage_cannot_search_pcb(engine, mode):

    results = engine.search(
        username="technicien_cablage",
        query="Mouse Bite Short Circuit PCB",
        mode=mode,
        top_k=5
    )

    assert results

    assert all(
        r["document_id"] in CABLAGE_DOCUMENTS
        for r in results
    )


def test_responsable_search(engine):

    results = engine.search(
        username="responsable",
        query="Defauts PCB et cablage",
        mode="multimodal",
        top_k=5
    )

    assert results

    assert all(
        r["document_id"] in ALL_DOCUMENTS
        for r in results
    )


def test_unknown_user(engine):

    with pytest.raises(PermissionError):

        engine.search(
            username="utilisateur_inconnu",
            query="Defauts PCB",
            mode="multimodal"
        )


# ==========================================
# TESTS D'ACCES AUX PAGES
# ==========================================

def test_pcb_cannot_open_cablage_page(access):

    with pytest.raises(PermissionError):

        access.get_page(
            "technicien_pcb",
            CABLAGE_ID,
            4
        )


def test_cablage_cannot_open_pcb_page(access):

    with pytest.raises(PermissionError):

        access.get_page(
            "technicien_cablage",
            PCB_ID,
            4
        )


# ==========================================
# TESTS D'ACCES AUX IMAGES
# ==========================================

def test_pcb_cannot_open_cablage_image(access):

    with pytest.raises(PermissionError):

        access.get_image(
            "technicien_pcb",
            CABLAGE_ID,
            "p4_image_6"
        )


def test_cablage_cannot_open_pcb_image(access):

    with pytest.raises(PermissionError):

        access.get_image(
            "technicien_cablage",
            PCB_ID,
            "p4_image_0"
        )


# ==========================================
# TEST RESPONSABLE
# ==========================================

def test_responsable_both_documents(access):

    for document_id in ALL_DOCUMENTS:

        data = access.get_page(
            "responsable",
            document_id,
            4
        )

        assert data.startswith(b"\x89PNG")


# ==========================================
# TESTS SPECIFIQUES AU PDF SCANNE
# ==========================================

def test_scan_page_authorized(access):

    data = access.get_page(
        "technicien_pcb",
        SCAN_ID,
        1
    )

    assert data.startswith(b"\x89PNG")


def test_scan_page_denied(access):

    with pytest.raises(PermissionError):

        access.get_page(
            "technicien_cablage",
            SCAN_ID,
            1
        )


def test_scan_ocr_search(engine):

    results = engine.search(
        username="technicien_pcb",
        query="Mouse Bite Short Circuit PCB",
        mode="texte",
        top_k=20
    )

    assert any(
        r["document_id"] == SCAN_ID
        for r in results
    ), "Le document OCR est absent des resultats."


def test_scan_search_denied(engine):

    results = engine.search(
        username="technicien_cablage",
        query="Mouse Bite Short Circuit PCB",
        mode="multimodal",
        top_k=5
    )

    assert results

    assert all(
        r["document_id"] in CABLAGE_DOCUMENTS
        for r in results
    )
