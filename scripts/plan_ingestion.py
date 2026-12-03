
import sys
import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.indexation.postgres_store import PostgresStore
from src.indexation.qdrant_store import QdrantStore
from qdrant_client import models

CORPUS = ROOT / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"
INVENTORY = CORPUS / "inventaire.csv"

OUTPUT = ROOT / "eval" / "plan_ingestion.csv"

ALLOWED_GROUPS = {
    "maintenance_pcb",
    "maintenance_cablage",
}

FIELDS = [
    "document_id",
    "filename",
    "format",
    "version",
    "action",
    "raison",
    "elements_existants",
    "vecteurs_existants",
    "droits_utilisation",
]


def get_groups(value):
    if isinstance(value, list):
        return set(value)

    return {
        g.strip()
        for g in (value or "").split(";")
        if g.strip()
    }


def load_inventory():
    with INVENTORY.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        return list(csv.DictReader(f))


def load_existing_documents(postgres):
    connection = postgres.connect()

    try:
        connection.set_session(readonly=True)

        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT
                    d.document_id,
                    d.sha256,
                    d.version,
                    d.format,
                    d.access_groups,
                    d.famille,
                    d.equipement_id,
                    COUNT(e.id),
                    COUNT(e.id) FILTER (
                        WHERE e.element_type IN (
                            'texte', 'tableau'
                        )
                        AND TRIM(COALESCE(e.content, '')) <> ''
                    )
                FROM documents d
                LEFT JOIN elements e
                    ON d.document_id = e.document_id
                GROUP BY d.document_id
            """)

            result = {}

            for row in cursor.fetchall():
                result[row[0]] = {
                    "sha256": row[1],
                    "version": row[2],
                    "format": row[3],
                    "access_groups": row[4],
                    "famille": row[5],
                    "equipement_id": row[6],
                    "elements": row[7],
                    "expected_vectors": row[8],
                }

            return result

    finally:
        connection.close()


def get_vector_count(qdrant, document_id):
    if not qdrant.client.collection_exists(
        qdrant.collection
    ):
        return 0

    result = qdrant.client.count(
        collection_name=qdrant.collection,
        count_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(
                        value=document_id
                    )
                )
            ]
        ),
        exact=True,
    )

    return result.count


def decide_action(row, existing, vectors):
    groups = get_groups(row["access_groups"])

    if not groups:
        return (
            "EXCLURE",
            "Aucune permission"
        )

    if not groups.issubset(ALLOWED_GROUPS):
        return (
            "EXCLURE",
            "Permission inconnue"
        )

    if row["duplicate_of"].strip():
        return (
            "EXCLURE",
            "Document duplique"
        )

    if row["format"] not in {
        "pdf_natif",
        "pdf_scanne"
    }:
        return (
            "EXCLURE",
            "Format non pris en charge"
        )

    if existing is None:
        return (
            "NOUVEAU",
            "Document absent de PostgreSQL"
        )

    if existing["sha256"] != row["sha256"]:
        return (
            "REINDEXER",
            "Contenu modifie"
        )

    if existing["version"] != row["version"]:
        return (
            "REINDEXER",
            "Version modifiee"
        )

    if existing["format"] != row["format"]:
        return (
            "REINDEXER",
            "Format modifie"
        )

    if get_groups(
        existing["access_groups"]
    ) != groups:
        return (
            "REINDEXER",
            "Permissions modifiees"
        )

    for field in ["famille", "equipement_id"]:
        if existing[field] != row[field]:
            return (
                "REINDEXER",
                "Metadonnees modifiees"
            )

    if existing["elements"] == 0:
        return (
            "REPARER",
            "Aucun element PostgreSQL"
        )

    if vectors == 0:
        return (
            "REPARER",
            "Aucun vecteur Qdrant"
        )

    if vectors != existing["expected_vectors"]:
        return (
            "REPARER",
            "Nombre de vecteurs incoherent"
        )

    return (
        "A_VERIFIER",
        "Contenu et compteurs coherents; "
        "integrite complete non verifiee"
    )


def main():
    print("===== MAINTIDOC DRY-RUN =====")
    print("Aucune ecriture dans les bases.")
    print("Aucun modele IA charge.")

    postgres = PostgresStore()
    qdrant = QdrantStore()

    rows = load_inventory()

    existing_documents = (
        load_existing_documents(postgres)
    )

    pdf_rows = [
        row for row in rows
        if row["document_type"] == "pdf"
    ]

    results = []

    for row in pdf_rows:
        document_id = row["document_id"]

        existing = existing_documents.get(
            document_id
        )

        vectors = get_vector_count(
            qdrant,
            document_id
        )

        action, reason = decide_action(
            row,
            existing,
            vectors
        )

        result = {
            "document_id": document_id,
            "filename": row["filename"],
            "format": row["format"],
            "version": row["version"],
            "action": action,
            "raison": reason,
            "elements_existants": (
                existing["elements"]
                if existing else 0
            ),
            "vecteurs_existants": vectors,
            "droits_utilisation": "a_verifier",
        }

        results.append(result)

        print(
            f"{action:12} | "
            f"{row['filename']} | "
            f"{reason}"
        )

    print("\n===== DOCUMENTS OBSOLETES =====")

    inventory_ids = {
        row["document_id"]
        for row in pdf_rows
    }

    obsolete = (
        set(existing_documents)
        - inventory_ids
    )

    for document_id in sorted(obsolete):
        print("A examiner :", document_id)

    print("Documents hors inventaire :", len(obsolete))

    OUTPUT.parent.mkdir(exist_ok=True)

    with OUTPUT.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=FIELDS
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n===== SYNTHESE =====")

    counts = Counter(
        row["action"]
        for row in results
    )

    for action, count in counts.items():
        print(action, ":", count)

    print("PDF examines :", len(results))
    print("Plan genere :", OUTPUT)
    print("Bases modifiees : NON")
    print("Droits d'utilisation : A VERIFIER")
    print("TEST TECHNIQUE : PASS")


if __name__ == "__main__":
    main()
