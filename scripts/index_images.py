
import sys
import io
import time
from pathlib import Path

import numpy as np
import torch

from PIL import Image
from qdrant_client import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.indexation.postgres_store import PostgresStore
from src.indexation.minio_store import MinioStore
from src.indexation.embeddings_image import ImageEmbedder
from src.indexation.qdrant_image_store import QdrantImageStore


# Corpus pilote uniquement.
# Les autres documents restent exclus
# jusqu'a validation de leurs droits.

ALLOWED_DOCUMENTS = {"boite-cart.pdf"}

ALLOWED_GROUPS = {
    "maintenance_pcb",
    "maintenance_cablage"
}

BATCH_SIZE = 4


def load_images(postgres):

    connection = postgres.connect()

    try:

        connection.set_session(readonly=True)

        with connection.cursor() as cursor:

            cursor.execute("""
                SELECT
                    e.id,
                    e.document_id,
                    e.page,
                    e.element_id,
                    e.object_key,
                    d.filename,
                    d.relative_path,
                    d.version,
                    d.equipement_id,
                    d.famille,
                    d.access_groups,
                    d.sha256
                FROM elements e
                JOIN documents d
                    ON e.document_id = d.document_id
                WHERE e.element_type = 'image'
                AND e.object_key IS NOT NULL
                ORDER BY d.filename, e.page, e.element_id
            """)

            columns = [
                "id",
                "document_id",
                "page",
                "element_id",
                "object_key",
                "filename",
                "relative_path",
                "version",
                "equipement_id",
                "famille",
                "access_groups",
                "sha256"
            ]

            return [
                dict(zip(columns, row))
                for row in cursor.fetchall()
            ]

    finally:
        connection.close()


def synchronize():

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():

    print("===== INDEXATION VISUELLE MAINTIDOC =====")

    postgres = PostgresStore()
    minio = MinioStore()
    store = QdrantImageStore()

    store.initialize()

    records = load_images(postgres)

    records = [
        row for row in records
        if row["filename"] in ALLOWED_DOCUMENTS
        and row["access_groups"]
        and set(row["access_groups"]).issubset(
            ALLOWED_GROUPS
        )
    ]

    print("Images eligibles :", len(records))

    if not records:
        raise RuntimeError(
            "Aucune image autorisee a indexer."
        )

    print("\nChargement de CLIP...")

    embedder = ImageEmbedder(
        multilingual=True
    )

    if embedder.dimension != store.dimension:
        raise RuntimeError(
            "Dimension CLIP incompatible."
        )

    total = 0
    indexed_ids = []

    synchronize()
    start = time.perf_counter()

    for i in range(0, len(records), BATCH_SIZE):

        batch = records[i:i + BATCH_SIZE]

        images = []

        try:

            for row in batch:

                data = minio.download_bytes(
                    row["object_key"]
                )

                with Image.open(
                    io.BytesIO(data)
                ) as image:

                    images.append(
                        image.convert("RGB")
                    )

            vectors = embedder.encode_images(
                images
            )

            vectors = np.asarray(vectors)

            expected_shape = (
                len(batch),
                store.dimension
            )

            if vectors.shape != expected_shape:
                raise RuntimeError(
                    "Dimensions invalides."
                )

            if not np.isfinite(vectors).all():
                raise RuntimeError(
                    "Vecteurs non finis."
                )

            norms = np.linalg.norm(
                vectors,
                axis=1
            )

            if not np.allclose(
                norms, 1.0, atol=1e-3
            ):
                raise RuntimeError(
                    "Vecteurs non normalises."
                )

            points = []

            for row, vector in zip(batch, vectors):

                payload = {
                    "document_id": row["document_id"],
                    "filename": row["filename"],
                    "relative_path": row["relative_path"],
                    "page": row["page"],
                    "element_id": row["element_id"],
                    "type": "image",
                    "version": row["version"],
                    "equipement_id": row["equipement_id"],
                    "famille": row["famille"],
                    "access_groups": row["access_groups"],
                    "sha256": row["sha256"],
                    "object_key": row["object_key"],
                    "model": embedder.image_model_name
                }

                points.append(
                    models.PointStruct(
                        id=row["id"],
                        vector=vector.tolist(),
                        payload=payload
                    )
                )

                indexed_ids.append(row["id"])

            store.insert(points)

            total += len(points)

            print(
                f"Images indexees : "
                f"{total}/{len(records)}"
            )

        finally:

            for image in images:
                image.close()

    synchronize()

    duration = time.perf_counter() - start

    print("\n===== VALIDATION =====")

    stored = store.client.retrieve(
        collection_name=store.collection,
        ids=indexed_ids,
        with_payload=True,
        with_vectors=False
    )

    assert {
        str(point.id) for point in stored
    } == set(indexed_ids)

    expected = {
        row["id"]: row
        for row in records
    }

    for point in stored:

        row = expected[str(point.id)]

        assert set(
            point.payload["access_groups"]
        ) == set(row["access_groups"])

        assert (
            point.payload["object_key"]
            == row["object_key"]
        )

        assert (
            point.payload["page"]
            == row["page"]
        )

    print("Images traitees :", total)
    print("Vecteurs verifies :", len(stored))
    print("Collection :", store.collection)
    print("Dimension :", store.dimension)
    print("Device :", embedder.device)
    print("Temps indexation :", round(duration, 3), "s")
    print("Vecteurs dans Qdrant :", store.count())

    assert total == len(records)

    print("TEST TECHNIQUE : PASS")


if __name__ == "__main__":
    main()
