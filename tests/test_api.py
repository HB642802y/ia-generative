
from pathlib import Path

import httpx
import pytest


BASE_URL = "http://127.0.0.1:8000"

ROOT = Path(__file__).resolve().parents[1]

PCB_ID = "DOC-d1419d8b11c3a541"

CABLAGE_ID = "DOC-256ae306de394a6b"

SCAN_ID = "DOC-1cd26ed185c155e7"

PCB_DOCUMENTS = {PCB_ID, SCAN_ID}

CABLAGE_DOCUMENTS = {CABLAGE_ID}

ALL_DOCUMENTS = (
    PCB_DOCUMENTS | CABLAGE_DOCUMENTS
)


@pytest.fixture(scope="module")
def client():

    with httpx.Client(
        base_url=BASE_URL,
        timeout=180.0
    ) as client:

        yield client


# ==========================================
# SERVICES
# ==========================================

def test_api_root(client):

    response = client.get("/")

    assert response.status_code == 200

    assert response.json()["application"] == "MaintiDoc"


def test_api_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"

    services = data["services"]

    assert services["postgres"] == "up"
    assert services["qdrant"] == "up"
    assert services["minio"] == "up"

    assert services["text_vectors"] > 0
    assert services["image_vectors"] > 0


def test_api_users(client):

    response = client.get("/users")

    assert response.status_code == 200

    users = {
        user["username"]: set(user["groups"])
        for user in response.json()["users"]
    }

    assert users["technicien_pcb"] == {
        "maintenance_pcb"
    }

    assert users["technicien_cablage"] == {
        "maintenance_cablage"
    }

    assert users["responsable"] == {
        "maintenance_pcb",
        "maintenance_cablage"
    }


# ==========================================
# RECHERCHE ET ACL
# ==========================================

@pytest.mark.parametrize(
    "username,query,allowed",
    [
        (
            "technicien_pcb",
            "WHD-YOLOv8n wire harness",
            PCB_DOCUMENTS
        ),
        (
            "technicien_cablage",
            "Mouse Bite Short Circuit PCB",
            CABLAGE_DOCUMENTS
        ),
        (
            "responsable",
            "Defauts PCB et cablage",
            ALL_DOCUMENTS
        )
    ]
)
def test_api_search_acl(
    client, username, query, allowed
):

    response = client.post(
        "/search",
        data={
            "username": username,
            "query": query,
            "mode": "multimodal",
            "top_k": 5
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert 1 <= data["count"] <= 5

    assert data["count"] == len(data["results"])

    assert all(
        result["document_id"] in allowed
        for result in data["results"]
    )


def test_api_unknown_user(client):

    response = client.post(
        "/search",
        data={
            "username": "utilisateur_inconnu",
            "query": "Defauts PCB"
        }
    )

    assert response.status_code == 403


def test_api_empty_query(client):

    response = client.post(
        "/search",
        data={
            "username": "technicien_pcb",
            "query": ""
        }
    )

    assert response.status_code == 400


def test_api_invalid_top_k(client):

    response = client.post(
        "/search",
        data={
            "username": "technicien_pcb",
            "query": "PCB",
            "top_k": 100
        }
    )

    assert response.status_code == 422


# ==========================================
# CONSULTATION DES PAGES
# ==========================================

@pytest.mark.parametrize(
    "username,document_id,status",
    [
        ("technicien_pcb", PCB_ID, 200),
        ("technicien_cablage", PCB_ID, 403),
        ("technicien_pcb", CABLAGE_ID, 403),
        ("technicien_cablage", CABLAGE_ID, 200),
        ("technicien_pcb", SCAN_ID, 200),
        ("technicien_cablage", SCAN_ID, 403),
        ("responsable", PCB_ID, 200),
        ("responsable", CABLAGE_ID, 200),
        ("responsable", SCAN_ID, 200)
    ]
)
def test_api_page_acl(
    client, username, document_id, status
):

    response = client.get(
        f"/documents/{document_id}/pages/4",
        params={"username": username}
    )

    assert response.status_code == status

    if status == 200:

        assert response.content.startswith(
            b"\x89PNG"
        )

        assert response.headers[
            "content-type"
        ].startswith("image/png")

        assert response.headers.get(
            "cache-control"
        ) == "no-store"


# ==========================================
# CONSULTATION DES IMAGES
# ==========================================

@pytest.mark.parametrize(
    "username,status",
    [
        ("technicien_pcb", 200),
        ("technicien_cablage", 403),
        ("responsable", 200)
    ]
)
def test_api_image_acl(
    client, username, status
):

    response = client.get(
        f"/documents/{PCB_ID}/images/p4_image_0",
        params={"username": username}
    )

    assert response.status_code == status

    if status == 200:

        assert response.content.startswith(
            b"\x89PNG"
        )


# ==========================================
# RECHERCHE AVEC PHOTO
# ==========================================

@pytest.mark.parametrize(
    "username,allowed",
    [
        ("technicien_pcb", PCB_DOCUMENTS),
        ("technicien_cablage", CABLAGE_DOCUMENTS)
    ]
)
def test_api_photo_search(
    client, username, allowed
):

    folder = (
        ROOT
        / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"
        / "images"
        / "images"
    )

    photos = sorted(folder.glob("mb_sc2*.jpg"))

    assert photos, "Photo de test introuvable."

    photo = photos[0]

    with photo.open("rb") as file:

        response = client.post(
            "/search",
            data={
                "username": username,
                "query": "Court-circuit PCB",
                "mode": "multimodal",
                "top_k": 5
            },
            files={
                "photo": (
                    photo.name,
                    file,
                    "image/jpeg"
                )
            }
        )

    assert response.status_code == 200

    data = response.json()

    assert data["photo"] is True

    assert data["results"]

    assert all(
        result["document_id"] in allowed
        for result in data["results"]
    )

    assert any(
        "image_image" in result["sources"]
        for result in data["results"]
    )


def test_api_invalid_photo(client):

    response = client.post(
        "/search",
        data={
            "username": "technicien_pcb",
            "query": "PCB"
        },
        files={
            "photo": (
                "invalid.jpg",
                b"invalid image content",
                "image/jpeg"
            )
        }
    )

    assert response.status_code == 400
