
import pytest

from src.acces.document_access import DocumentAccess
from src.indexation.postgres_store import PostgresStore


@pytest.fixture(scope="module")
def access():

    return DocumentAccess()


@pytest.fixture(scope="module")
def document_id():

    connection = PostgresStore().connect()

    try:

        with connection.cursor() as cursor:

            cursor.execute("""
                SELECT document_id
                FROM documents
                WHERE filename = %s
            """, ("boite-cart.pdf",))

            row = cursor.fetchone()

            assert row is not None

            return row[0]

    finally:

        connection.close()


def test_pcb_page_authorized(access, document_id):

    data = access.get_page(
        "technicien_pcb",
        document_id,
        4
    )

    assert data.startswith(b"\x89PNG")


def test_pcb_image_authorized(access, document_id):

    data = access.get_image(
        "technicien_pcb",
        document_id,
        "p4_image_0"
    )

    assert len(data) > 0


def test_cablage_page_denied(access, document_id):

    with pytest.raises(PermissionError):

        access.get_page(
            "technicien_cablage",
            document_id,
            4
        )


def test_cablage_image_denied(access, document_id):

    with pytest.raises(PermissionError):

        access.get_image(
            "technicien_cablage",
            document_id,
            "p4_image_0"
        )


def test_responsable_authorized(access, document_id):

    data = access.get_page(
        "responsable",
        document_id,
        4
    )

    assert data.startswith(b"\x89PNG")


def test_unknown_user_denied(access, document_id):

    with pytest.raises(PermissionError):

        access.get_page(
            "utilisateur_inconnu",
            document_id,
            4
        )


def test_invalid_page(access, document_id):

    with pytest.raises(ValueError):

        access.get_page(
            "technicien_pcb",
            document_id,
            0
        )


def test_unknown_document(access):

    with pytest.raises(PermissionError):

        access.get_page(
            "technicien_pcb",
            "DOCUMENT-INEXISTANT",
            1
        )


def test_unknown_image(access, document_id):

    with pytest.raises(PermissionError):

        access.get_image(
            "technicien_pcb",
            document_id,
            "image_inexistante"
        )
