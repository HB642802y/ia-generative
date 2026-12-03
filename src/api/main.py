
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Optional, Literal

import io
import time
import yaml

from PIL import Image
from fastapi import (
    FastAPI,
    HTTPException,
    UploadFile,
    File,
    Form,
    Query
)
from fastapi.responses import Response

from src.recherche.multimodal_search import MultimodalSearch
from src.acces.document_access import DocumentAccess
from src.acces.permissions import get_user_groups
from src.indexation.postgres_store import PostgresStore
from src.indexation.minio_store import MinioStore
from src.indexation.qdrant_store import QdrantStore
from src.indexation.qdrant_image_store import QdrantImageStore


ROOT = Path(__file__).resolve().parents[2]

MAX_IMAGE_SIZE = 10 * 1024 * 1024

SEARCH_LOCK = Lock()


app = FastAPI(
    title="MaintiDoc API",
    description=(
        "Recherche documentaire multimodale "
        "avec controle d'acces ACL."
    ),
    version="0.2.0"
)


# ==========================================
# SERVICES PARTAGES
# ==========================================

@lru_cache(maxsize=1)
def get_engine():
    return MultimodalSearch()


@lru_cache(maxsize=1)
def get_document_access():
    return DocumentAccess()


# ==========================================
# ACCUEIL
# ==========================================

@app.get("/")
def root():

    return {
        "application": "MaintiDoc",
        "version": "0.2.0",
        "livrable": "L2",
        "documentation": "/docs"
    }


# ==========================================
# ETAT DES SERVICES
# ==========================================

@app.get("/health")
def health():

    services = {}

    try:

        connection = PostgresStore().connect()

        try:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
                cursor.fetchone()

            services["postgres"] = "up"

        finally:
            connection.close()

    except Exception:
        services["postgres"] = "down"

    try:

        text_store = QdrantStore()
        image_store = QdrantImageStore()

        services["qdrant"] = "up"

        services["text_vectors"] = text_store.count()
        services["image_vectors"] = image_store.count()

    except Exception:
        services["qdrant"] = "down"

    try:

        store = MinioStore()

        exists = store.client.bucket_exists(
            store.bucket
        )

        services["minio"] = (
            "up" if exists else "down"
        )

    except Exception:
        services["minio"] = "down"

    healthy = all(
        services.get(name) == "up"
        for name in [
            "postgres",
            "qdrant",
            "minio"
        ]
    )

    return {
        "status": "ok" if healthy else "degraded",
        "services": services
    }


# ==========================================
# UTILISATEURS FICTIFS
# ==========================================

@app.get("/users")
def users():

    usernames = [
        "technicien_pcb",
        "technicien_cablage",
        "responsable"
    ]

    return {
        "users": [
            {
                "username": username,
                "groups": get_user_groups(username)
            }
            for username in usernames
        ]
    }


# ==========================================
# RECHERCHE MULTIMODALE
# ==========================================

@app.post("/search")
def search(
    username: str = Form(...),
    query: Optional[str] = Form(None),
    mode: Literal[
        "texte",
        "visuel",
        "multimodal"
    ] = Form("multimodal"),
    top_k: int = Form(5, ge=1, le=20),
    photo: Optional[UploadFile] = File(None)
):

    start = time.perf_counter()

    try:

        get_user_groups(username)

        query = (query or "").strip()

        if not query and photo is None:

            raise HTTPException(
                status_code=400,
                detail="Une question ou une photo est requise."
            )

        if mode == "texte" and not query:

            raise HTTPException(
                status_code=400,
                detail="Le mode texte exige une question."
            )

        with TemporaryDirectory() as directory:

            image_path = None

            if photo is not None:

                data = photo.file.read(
                    MAX_IMAGE_SIZE + 1
                )

                if len(data) > MAX_IMAGE_SIZE:

                    raise HTTPException(
                        status_code=413,
                        detail="Image superieure a 10 Mo."
                    )

                try:

                    with Image.open(
                        io.BytesIO(data)
                    ) as image:

                        if image.format not in {
                            "JPEG", "PNG", "WEBP"
                        }:
                            raise ValueError(
                                "Format non autorise."
                            )

                        if (
                            image.width * image.height
                            > 20_000_000
                        ):
                            raise ValueError(
                                "Dimensions trop grandes."
                            )

                        image_path = (
                            Path(directory)
                            / "query.png"
                        )

                        image.convert("RGB").save(
                            image_path
                        )

                except Exception:

                    raise HTTPException(
                        status_code=400,
                        detail="Image invalide ou non supportee."
                    )

            with SEARCH_LOCK:

                results = get_engine().search(
                    username=username,
                    query=query,
                    image_path=image_path,
                    top_k=top_k,
                    mode=mode
                )

        return {
            "username": username,
            "query": query,
            "mode": mode,
            "photo": photo is not None,
            "count": len(results),
            "duration_seconds": round(
                time.perf_counter() - start,
                3
            ),
            "results": results
        }

    except PermissionError:

        raise HTTPException(
            status_code=403,
            detail="Acces refuse."
        )

    except HTTPException:
        raise

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Erreur interne de recherche."
        )


# ==========================================
# CONSULTATION SECURISEE DES PAGES
# ==========================================

@app.get("/documents/{document_id}/pages/{page}")
def document_page(
    document_id: str,
    page: int,
    username: str = Query(...)
):

    try:

        data = get_document_access().get_page(
            username,
            document_id,
            page
        )

        return Response(
            content=data,
            media_type="image/png",
            headers={"Cache-Control": "no-store"}
        )

    except PermissionError:

        raise HTTPException(
            status_code=403,
            detail="Acces refuse."
        )

    except ValueError:

        raise HTTPException(
            status_code=400,
            detail="Page invalide ou inexistante."
        )

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Erreur interne."
        )


# ==========================================
# CONSULTATION SECURISEE DES IMAGES
# ==========================================

@app.get(
    "/documents/{document_id}/images/{element_id}"
)
def document_image(
    document_id: str,
    element_id: str,
    username: str = Query(...)
):

    try:

        data = get_document_access().get_image(
            username,
            document_id,
            element_id
        )

        with Image.open(io.BytesIO(data)) as image:

            buffer = io.BytesIO()

            image.convert("RGB").save(
                buffer,
                format="PNG"
            )

        return Response(
            content=buffer.getvalue(),
            media_type="image/png",
            headers={"Cache-Control": "no-store"}
        )

    except PermissionError:

        raise HTTPException(
            status_code=403,
            detail="Acces refuse."
        )

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Erreur interne."
        )
