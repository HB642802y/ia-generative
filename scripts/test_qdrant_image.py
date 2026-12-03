
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qdrant_client import models

from src.indexation.qdrant_image_store import (
    QdrantImageStore
)


def main():

    print("===== TEST INDEX VISUEL =====")

    store = QdrantImageStore()
    store.initialize()

    initial_count = store.count()

    print("Vecteurs avant test :", initial_count)

    pcb_id = str(uuid.uuid4())
    cable_id = str(uuid.uuid4())

    vector = [0.0] * 512
    vector[0] = 1.0

    points = [
        models.PointStruct(
            id=pcb_id,
            vector=vector,
            payload={
                "document_id": "TEST-PCB",
                "type": "image",
                "famille": "PCB",
                "version": "test",
                "access_groups": [
                    "maintenance_pcb"
                ]
            }
        ),
        models.PointStruct(
            id=cable_id,
            vector=vector,
            payload={
                "document_id": "TEST-CABLE",
                "type": "image",
                "famille": "CABLAGE",
                "version": "test",
                "access_groups": [
                    "maintenance_cablage"
                ]
            }
        )
    ]

    try:

        store.insert(points)

        assert store.count() == initial_count + 2

        print("Insertion des vecteurs : PASS")

        pcb_results = store.search(
            vector,
            ["maintenance_pcb"],
            top_k=100
        )

        pcb_ids = {
            str(p.id) for p in pcb_results
        }

        assert pcb_id in pcb_ids
        assert cable_id not in pcb_ids

        print("Filtrage utilisateur PCB : PASS")

        cable_results = store.search(
            vector,
            ["maintenance_cablage"],
            top_k=100
        )

        cable_ids = {
            str(p.id) for p in cable_results
        }

        assert cable_id in cable_ids
        assert pcb_id not in cable_ids

        print("Filtrage utilisateur cablage : PASS")

        manager_results = store.search(
            vector,
            [
                "maintenance_pcb",
                "maintenance_cablage"
            ],
            top_k=100
        )

        manager_ids = {
            str(p.id) for p in manager_results
        }

        assert pcb_id in manager_ids
        assert cable_id in manager_ids

        print("Filtrage responsable : PASS")

        try:
            store.search(vector, [])

        except PermissionError:
            print("Utilisateur sans groupe : PASS")

        else:
            raise AssertionError(
                "Acces non autorise accepte."
            )

    finally:

        store.client.delete(
            collection_name=store.collection,
            points_selector=models.PointIdsList(
                points=[pcb_id, cable_id]
            ),
            wait=True
        )

    assert store.count() == initial_count

    print("Donnees temporaires supprimees.")
    print("Vecteurs finaux :", store.count())
    print("TEST TECHNIQUE : PASS")


if __name__ == "__main__":
    main()
