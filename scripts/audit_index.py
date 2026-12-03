
import sys
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qdrant_client import models
from src.indexation.postgres_store import PostgresStore
from src.indexation.qdrant_store import QdrantStore
from src.indexation.minio_store import MinioStore

CORPUS = ROOT / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"
INVENTORY = CORPUS / "inventaire.csv"


def main():

    print("===== AUDIT INDEX MAINTIDOC =====")

    postgres = PostgresStore()
    qdrant = QdrantStore()
    minio = MinioStore()

    errors = []

    with INVENTORY.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        inventory = {
            row["document_id"]: row
            for row in csv.DictReader(f)
        }

    connection = postgres.connect()

    try:
        connection.set_session(readonly=True)

        with connection.cursor() as cursor:

            cursor.execute("""
                SELECT document_id, filename,
                       version, sha256, access_groups
                FROM documents
            """)

            documents = cursor.fetchall()

            print("Documents PostgreSQL :", len(documents))

            all_expected_ids = set()

            for doc_id, filename, version, sha, groups in documents:

                print("\n===== DOCUMENT =====")
                print("Fichier :", filename)
                print("Version :", version)
                print("Permissions :", groups)

                row = inventory.get(doc_id)

                if row is None:
                    errors.append(
                        f"Document hors inventaire : {doc_id}"
                    )
                    continue

                expected_groups = {
                    g.strip()
                    for g in row["access_groups"].split(";")
                    if g.strip()
                }

                if not expected_groups:
                    errors.append(
                        f"Document non autorise : {filename}"
                    )

                if set(groups or []) != expected_groups:
                    errors.append(
                        f"Permissions PostgreSQL invalides : {filename}"
                    )

                if sha != row["sha256"]:
                    errors.append(
                        f"Hash PostgreSQL invalide : {filename}"
                    )

                if version != row["version"]:
                    errors.append(
                        f"Version invalide : {filename}"
                    )

                cursor.execute("""
                    SELECT id, element_type, content,
                           object_key, page, element_id
                    FROM elements
                    WHERE document_id = %s
                """, (doc_id,))

                elements = cursor.fetchall()

                texts = [
                    e for e in elements
                    if e[1] == "texte"
                ]

                tables = [
                    e for e in elements
                    if e[1] == "tableau"
                ]

                images = [
                    e for e in elements
                    if e[1] == "image"
                ]

                print("\n--- PostgreSQL ---")
                print("Textes :", len(texts))
                print("Tableaux :", len(tables))
                print("Images :", len(images))
                print("Total :", len(elements))

                expected = {
                    e[0]: e
                    for e in texts + tables
                    if e[2] and e[2].strip()
                }

                all_expected_ids.update(expected)

                if not expected:
                    errors.append(
                        f"Aucun texte indexable : {filename}"
                    )

                points = []
                offset = None

                while True:

                    batch, offset = qdrant.client.scroll(
                        collection_name=qdrant.collection,
                        scroll_filter=models.Filter(
                            must=[
                                models.FieldCondition(
                                    key="document_id",
                                    match=models.MatchValue(
                                        value=doc_id
                                    )
                                )
                            ]
                        ),
                        limit=100,
                        offset=offset,
                        with_payload=True,
                        with_vectors=False
                    )

                    points.extend(batch)

                    if offset is None:
                        break

                actual_ids = {
                    str(point.id)
                    for point in points
                }

                missing = set(expected) - actual_ids
                unexpected = actual_ids - set(expected)

                print("\n--- Qdrant ---")
                print("Vecteurs attendus :", len(expected))
                print("Vecteurs presents :", len(actual_ids))
                print("Vecteurs manquants :", len(missing))
                print("Vecteurs inattendus :", len(unexpected))

                if missing or unexpected:
                    errors.append(
                        f"Identifiants Qdrant incoherents : {filename}"
                    )

                for point in points:

                    payload = point.payload or {}

                    if set(
                        payload.get("access_groups", [])
                    ) != expected_groups:
                        errors.append(
                            f"Permissions invalides : {point.id}"
                        )

                    if payload.get("sha256") != sha:
                        errors.append(
                            f"Hash invalide : {point.id}"
                        )

                    if payload.get("version") != version:
                        errors.append(
                            f"Version invalide : {point.id}"
                        )

                    element = expected.get(str(point.id))

                    if element:

                        expected_payload = {
                            "document_id": doc_id,
                            "filename": filename,
                            "type": element[1],
                            "content": element[2],
                            "object_key": element[3],
                            "page": element[4],
                            "element_id": element[5],
                        }

                        for key, value in expected_payload.items():

                            if payload.get(key) != value:
                                errors.append(
                                    f"Payload {key} invalide : {point.id}"
                                )

                print("\n--- MinIO ---")

                original_key = (
                    f"documents/{doc_id}/"
                    f"{version}/{sha}/original.pdf"
                )

                try:

                    data = minio.download_bytes(original_key)

                    actual_sha = hashlib.sha256(
                        data
                    ).hexdigest()

                    if actual_sha == sha:
                        print("PDF original : PASS")
                    else:
                        print("PDF original : FAIL")
                        errors.append(
                            f"PDF MinIO corrompu : {filename}"
                        )

                except Exception as exc:
                    errors.append(
                        f"PDF MinIO inaccessible : {exc}"
                    )

                valid_images = 0

                for image in images:

                    object_key = image[3]

                    if not object_key:
                        errors.append(
                            f"Image sans object_key : {image[0]}"
                        )
                        continue

                    try:

                        data = minio.download_bytes(object_key)

                        if data:
                            valid_images += 1
                        else:
                            errors.append(
                                f"Image vide : {object_key}"
                            )

                    except Exception as exc:
                        errors.append(
                            f"Image inaccessible : {exc}"
                        )

                print("Images attendues :", len(images))
                print("Images accessibles :", valid_images)

            total_vectors = qdrant.count()

            if total_vectors != len(all_expected_ids):
                errors.append(
                    "Nombre global de vecteurs incoherent"
                )

    finally:
        connection.close()

    print("\n===== SYNTHESE =====")
    print("Documents :", len(documents))
    print("Vecteurs :", total_vectors)
    print("Nombre d'erreurs :", len(errors))

    for error in errors:
        print("-", error)

    if errors or not documents:
        print("TEST TECHNIQUE : FAIL")
        raise SystemExit(1)

    print("TEST TECHNIQUE : PASS")


if __name__ == "__main__":
    main()
