
import sys
import csv
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qdrant_client import models

from src.ingestion.pdf_extractor import extract_pdf
from src.ingestion.chunking import chunk_elements
from src.indexation.embeddings_text import TextEmbedder
from src.indexation.qdrant_store import QdrantStore


CORPUS = ROOT / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"

INVENTORY = CORPUS / "inventaire.csv"


def main():

    print("===== INDEXATION TEXTUELLE =====")

    store = QdrantStore()
    store.initialize()

    embedder = TextEmbedder()

    with INVENTORY.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(csv.DictReader(f))

    total = 0
    expected_ids = []

    for row in rows:

        if row["document_type"] != "pdf":
            continue

        groups = [
            g.strip()
            for g in row["access_groups"].split(";")
            if g.strip()
        ]

        # Aucun document sans autorisation
        if not groups:
            print("Document ignore :", row["filename"])
            continue

        pdf = CORPUS / row["relative_path"]

        elements = chunk_elements(
            extract_pdf(pdf)
        )

        texts = [
            e for e in elements
            if e["type"] in ["texte", "tableau"]
            and e["content"].strip()
        ]

        if not texts:
            continue

        print("\nDocument :", pdf.name)
        print("Elements textuels :", len(texts))

        vectors = embedder.encode(
            [e["content"] for e in texts]
        )

        points = []

        for element, vector in zip(texts, vectors):

            point_id = str(uuid.uuid5(
                uuid.NAMESPACE_URL,
                row["document_id"]
                + ":" + row["version"]
                + ":" + row["sha256"]
                + ":" + element["element_id"]
            ))

            payload = {
                "document_id": row["document_id"],
                "filename": row["filename"],
                "relative_path": row["relative_path"],
                "version": row["version"],
                "equipement_id": row["equipement_id"],
                "famille": row["famille"],
                "access_groups": groups,
                "page": element["page"],
                "element_id": element["element_id"],
                "type": element["type"],
                "content": element["content"],
                "sha256": row["sha256"]
            }

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector.tolist(),
                    payload=payload
                )
            )

            expected_ids.append(point_id)

        store.insert(points)

        total += len(points)

    print("\n===== RESULTATS =====")
    print("Vecteurs indexes :", total)
    print("Vecteurs dans Qdrant :", store.count())

    stored = store.client.retrieve(
        collection_name=store.collection,
        ids=expected_ids,
        with_payload=True
    ) if expected_ids else []

    success = (
        total > 0
        and len(stored) == total
    )

    print("TEST :", "PASS" if success else "FAIL")

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
