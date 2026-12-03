
import sys
import csv
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.indexation.ingestion_state import IngestionState


INVENTORY = (
    ROOT
    / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"
    / "inventaire.csv"
)


def main():

    print("===== TEST INGESTION INCREMENTALE =====")

    state = IngestionState()
    state.initialize()

    with INVENTORY.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    row = next(
        r for r in rows
        if r["filename"] == "boite-cart.pdf"
    ).copy()

    # Identifiant temporaire pour ne pas modifier
    # l'etat du document reel.

    row["document_id"] = "TEST-" + str(uuid.uuid4())

    try:

        assert state.needs_ingestion(row)

        print("Nouveau document : PASS")

        state.save(row, "processing")

        assert state.needs_ingestion(row)

        print("Ingestion incomplete : PASS")

        state.save(
            row,
            status="success",
            elements=49,
            vectors=39,
            images=10
        )

        assert not state.needs_ingestion(row)

        print("Document inchange : PASS")

        modified = row.copy()
        modified["version"] = "2.0"

        assert state.needs_ingestion(modified)

        print("Modification version : PASS")

        modified = row.copy()
        modified["sha256"] = "0" * 64

        assert state.needs_ingestion(modified)

        print("Modification contenu : PASS")

        modified = row.copy()
        modified["access_groups"] = "maintenance_cablage"

        assert state.needs_ingestion(modified)

        print("Modification permissions : PASS")

        state.save(
            row,
            status="failed",
            error="Erreur simulee"
        )

        assert state.needs_ingestion(row)

        print("Reprise apres erreur : PASS")

    finally:

        connection = state.postgres.connect()

        try:
            with connection:
                with connection.cursor() as cursor:

                    cursor.execute("""
                        DELETE FROM ingestion_state
                        WHERE document_id = %s
                    """, (row["document_id"],))

        finally:
            connection.close()

    print("Donnees temporaires supprimees.")
    print("TEST TECHNIQUE : PASS")


if __name__ == "__main__":
    main()
