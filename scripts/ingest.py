
import sys
import io
import csv
import uuid
import time
import argparse
import hashlib
import mimetypes

from pathlib import Path

import numpy as np

from PIL import Image
from qdrant_client import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.pdf_extractor import extract_pdf
from src.ingestion.chunking import chunk_elements

from src.indexation.embeddings_text import TextEmbedder
from src.indexation.embeddings_image import ImageEmbedder

from src.indexation.qdrant_store import QdrantStore
from src.indexation.qdrant_image_store import QdrantImageStore

from src.indexation.postgres_store import PostgresStore
from src.indexation.minio_store import MinioStore
from src.indexation.ingestion_state import IngestionState


CORPUS = ROOT / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"

INVENTORY = CORPUS / "inventaire.csv"

ALLOWED_GROUPS = {
    "maintenance_pcb",
    "maintenance_cablage"
}

BATCH_SIZE = 4


def parse_args():

    parser = argparse.ArgumentParser(
        description="Ingestion multimodale MaintiDoc"
    )

    parser.add_argument(
        "--document",
        action="append",
        required=True,
        help="Nom du PDF dont les droits sont verifies"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true"
    )

    return parser.parse_args()


def load_documents(filenames):

    with INVENTORY.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(csv.DictReader(f))

    selected = []

    for filename in dict.fromkeys(filenames):

        matches = [
            row for row in rows
            if row["filename"] == filename
        ]

        if len(matches) != 1:

            raise ValueError(
                f"Document absent ou ambigu : {filename}"
            )

        row = matches[0]

        if row["document_type"] != "pdf":
            raise ValueError("Document non PDF.")

        if row["duplicate_of"].strip():
            raise ValueError("Document duplique.")

        if row["format"] not in {
            "pdf_natif", "pdf_scanne"
        }:
            raise ValueError("Format non supporte.")

        groups = {
            g.strip()
            for g in row["access_groups"].split(";")
            if g.strip()
        }

        if not groups or not groups.issubset(
            ALLOWED_GROUPS
        ):
            raise PermissionError(
                "Groupes ACL invalides."
            )

        path = (
            CORPUS / row["relative_path"]
        ).resolve()

        if not path.is_relative_to(
            CORPUS.resolve()
        ):
            raise ValueError("Chemin hors corpus.")

        if not path.is_file():
            raise FileNotFoundError(path)

        actual_hash = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        if actual_hash != row["sha256"]:
            raise RuntimeError(
                "SHA256 incorrect : " + filename
            )

        selected.append(
            (row, path, sorted(groups))
        )

    return selected


def validate_vectors(vectors, count, dimension):

    vectors = np.asarray(vectors)

    if vectors.shape != (count, dimension):
        raise RuntimeError(
            "Dimensions vectorielles invalides."
        )

    if not np.isfinite(vectors).all():
        raise RuntimeError(
            "Vecteurs non finis."
        )

    norms = np.linalg.norm(vectors, axis=1)

    if not np.allclose(
        norms, 1.0, atol=1e-3
    ):
        raise RuntimeError(
            "Vecteurs non normalises."
        )

    return vectors


def document_filter(document_id):

    return models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(
                    value=document_id
                )
            )
        ]
    )


def clear_document(
    document_id,
    postgres,
    text_store,
    image_store
):

    # Supprimer uniquement les anciens vecteurs
    # du document concerne.

    for store in [text_store, image_store]:

        store.client.delete(
            collection_name=store.collection,
            points_selector=models.FilterSelector(
                filter=document_filter(document_id)
            ),
            wait=True
        )

    # Supprimer les anciennes references SQL.

    connection = postgres.connect()

    try:

        with connection:

            with connection.cursor() as cursor:

                cursor.execute(
                    """
                    DELETE FROM elements
                    WHERE document_id = %s
                    """,
                    (document_id,)
                )

                cursor.execute(
                    """
                    DELETE FROM documents
                    WHERE document_id = %s
                    """,
                    (document_id,)
                )

    finally:
        connection.close()


def verify_count(store, document_id, expected):

    count = store.client.count(
        collection_name=store.collection,
        count_filter=document_filter(document_id),
        exact=True
    ).count

    if count != expected:

        raise RuntimeError(
            f"{store.collection} : "
            f"{count} vecteurs au lieu de {expected}"
        )


def ingest_document(
    row,
    path,
    groups,
    postgres,
    minio,
    text_store,
    image_store,
    text_embedder,
    image_embedder
):

    document_id = row["document_id"]

    scanned = row["format"] == "pdf_scanne"

    print("\nDocument :", row["filename"])
    print("Identifiant :", document_id)
    print("Format :", row["format"])
    print("ACL :", groups)

    # 1. Extraction et chunking

    elements = chunk_elements(
        extract_pdf(
            path,
            scanned=scanned
        )
    )

    if not elements:
        raise RuntimeError(
            "Aucun element extrait."
        )

    text_elements = [
        e for e in elements
        if e["type"] in {"texte", "tableau"}
        and e["content"].strip()
    ]

    image_elements = [
        e for e in elements
        if e["type"] == "image"
    ]

    if scanned and not any(
        e["type"] == "texte"
        for e in text_elements
    ):
        raise RuntimeError(
            "OCR sans texte exploitable."
        )

    if not text_elements and not image_elements:
        raise RuntimeError(
            "Aucun contenu indexable."
        )

    print("Elements :", len(elements))
    print("Textes et tableaux :", len(text_elements))
    print("Images :", len(image_elements))

    # 2. Reconstruction des index du document

    clear_document(
        document_id,
        postgres,
        text_store,
        image_store
    )

    postgres.save_document(row)

    prefix = (
        f"documents/{document_id}/"
        f"{row['version']}/{row['sha256']}"
    )

    original_key = f"{prefix}/original.pdf"

    minio.upload_file(
        path,
        original_key,
        content_type="application/pdf"
    )

    records = {}

    # 3. Stockage des elements

    for element in elements:

        point_id = str(uuid.uuid5(
            uuid.NAMESPACE_URL,
            document_id
            + ":" + row["version"]
            + ":" + row["sha256"]
            + ":" + element["element_id"]
        ))

        object_key = original_key

        if element["type"] == "image":

            extension = element["extension"]

            object_key = (
                f"{prefix}/images/"
                f"{element['element_id']}.{extension}"
            )

            mime = (
                mimetypes.guess_type(object_key)[0]
                or "application/octet-stream"
            )

            minio.upload_bytes(
                element["content"],
                object_key,
                content_type=mime
            )

        postgres.save_element(
            point_id,
            document_id,
            element,
            object_key
        )

        payload = {
            "document_id": document_id,
            "filename": row["filename"],
            "relative_path": row["relative_path"],
            "version": row["version"],
            "format": row["format"],
            "equipement_id": row["equipement_id"],
            "famille": row["famille"],
            "access_groups": groups,
            "page": element["page"],
            "element_id": element["element_id"],
            "type": element["type"],
            "sha256": row["sha256"],
            "object_key": object_key,
            "extraction_method": element.get(
                "extraction_method",
                "ocr" if scanned else "native"
            )
        }

        if element["type"] != "image":

            payload["content"] = element["content"]

            payload["model"] = "BAAI/bge-m3"

        else:

            payload["model"] = (
                image_embedder.image_model_name
            )

        records[element["element_id"]] = (
            point_id,
            payload
        )

    # 4. Indexation textuelle BGE-M3

    text_count = 0

    for i in range(
        0, len(text_elements), BATCH_SIZE
    ):

        batch = text_elements[i:i + BATCH_SIZE]

        vectors = text_embedder.encode([
            e["content"] for e in batch
        ])

        vectors = validate_vectors(
            vectors,
            len(batch),
            1024
        )

        points = []

        for element, vector in zip(batch, vectors):

            point_id, payload = records[
                element["element_id"]
            ]

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector.tolist(),
                    payload=payload
                )
            )

        text_store.insert(points)

        text_count += len(points)

        print(
            f"Texte : {text_count}/"
            f"{len(text_elements)}"
        )

    # 5. Indexation visuelle CLIP

    image_count = 0

    for i in range(
        0, len(image_elements), BATCH_SIZE
    ):

        batch = image_elements[i:i + BATCH_SIZE]

        images = []

        try:

            for element in batch:

                with Image.open(
                    io.BytesIO(element["content"])
                ) as image:

                    images.append(
                        image.convert("RGB")
                    )

            vectors = image_embedder.encode_images(
                images
            )

            vectors = validate_vectors(
                vectors,
                len(batch),
                512
            )

            points = []

            for element, vector in zip(
                batch, vectors
            ):

                point_id, payload = records[
                    element["element_id"]
                ]

                points.append(
                    models.PointStruct(
                        id=point_id,
                        vector=vector.tolist(),
                        payload=payload
                    )
                )

            image_store.insert(points)

            image_count += len(points)

            print(
                f"Images : {image_count}/"
                f"{len(image_elements)}"
            )

        finally:

            for image in images:
                image.close()

    # 6. Verification des collections

    verify_count(
        text_store,
        document_id,
        text_count
    )

    verify_count(
        image_store,
        document_id,
        image_count
    )

    return len(elements), text_count, image_count


def main():

    args = parse_args()

    print("===== INGESTION MULTIMODALE =====")

    documents = load_documents(args.document)

    print("\nDocuments selectionnes :")

    for row, path, groups in documents:

        print(
            row["filename"],
            "|", row["format"],
            "|", groups
        )

    if args.dry_run:

        print("\nSHA256 et metadonnees : PASS")
        print("DRY RUN : PASS")
        print("Aucune modification des bases.")
        return 0

    postgres = PostgresStore()
    postgres.initialize()

    minio = MinioStore()
    minio.initialize()

    text_store = QdrantStore()
    text_store.initialize()

    image_store = QdrantImageStore()
    image_store.initialize()

    state = IngestionState()
    state.initialize()

    print("\nChargement de BGE-M3...")
    text_embedder = TextEmbedder()

    print("\nChargement de CLIP...")
    image_embedder = ImageEmbedder(
        multilingual=True
    )

    totals = {
        "documents": 0,
        "elements": 0,
        "textes": 0,
        "images": 0,
        "failed": 0
    }

    start = time.perf_counter()

    for row, path, groups in documents:

        state.save(
            row,
            status="processing"
        )

        try:

            elements, textes, images = ingest_document(
                row,
                path,
                groups,
                postgres,
                minio,
                text_store,
                image_store,
                text_embedder,
                image_embedder
            )

            state.save(
                row,
                status="success",
                elements=elements,
                vectors=textes,
                images=images
            )

            totals["documents"] += 1
            totals["elements"] += elements
            totals["textes"] += textes
            totals["images"] += images

            print("DOCUMENT : PASS")

        except Exception as exc:

            totals["failed"] += 1

            state.save(
                row,
                status="failed",
                error=str(exc)
            )

            print("DOCUMENT : FAIL")
            print("Erreur :", exc)

            # Retirer les references partielles.

            clear_document(
                row["document_id"],
                postgres,
                text_store,
                image_store
            )

            # Arreter le traitement en cas d'echec.

            break

    duration = time.perf_counter() - start

    print("\n===== BILAN FINAL =====")

    for key, value in totals.items():
        print(key, ":", value)

    print(
        "Temps ingestion :",
        round(duration, 2),
        "s"
    )

    print(
        "Collection texte :",
        text_store.count()
    )

    print(
        "Collection image :",
        image_store.count()
    )

    success = (
        totals["failed"] == 0
        and totals["documents"] == len(documents)
    )

    print(
        "EXECUTION :",
        "PASS" if success else "FAIL"
    )

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
