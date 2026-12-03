
import sys
import time
import argparse

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.recherche.multimodal_search import (
    MultimodalSearch
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--user", required=True)
    parser.add_argument("--query")
    parser.add_argument("--image")
    parser.add_argument("--top-k", type=int, default=5)

    parser.add_argument(
        "--mode",
        choices=["texte", "visuel", "multimodal"],
        default="multimodal"
    )

    args = parser.parse_args()

    query = args.query

    if not query and not args.image:
        query = input("Votre question : ")

    print("===== RECHERCHE MAINTIDOC =====")
    print("Utilisateur :", args.user)
    print("Mode :", args.mode)
    print("Question :", query)
    print("Photo :", args.image)

    start = time.perf_counter()

    try:

        engine = MultimodalSearch()

        results = engine.search(
            username=args.user,
            query=query,
            image_path=args.image,
            top_k=args.top_k,
            mode=args.mode
        )

    except PermissionError as exc:

        print("ACCES REFUSE :", exc)
        raise SystemExit(1)

    except (ValueError, OSError) as exc:

        print("ERREUR :", exc)
        raise SystemExit(1)

    elapsed = time.perf_counter() - start

    if not results:
        print("Aucun resultat autorise.")

    for rank, result in enumerate(results, start=1):

        print(f"\n===== RESULTAT {rank} =====")

        print("Document :", result["filename"])
        print("Version :", result["version"])
        print("Page :", result["page"])
        print("Score RRF :", round(result["score_rrf"], 6))
        print("Sources :", ", ".join(result["sources"]))

        for element in result["elements"]:

            print("\nType :", element["type"])
            print("Element :", element["element_id"])

            if element["content"]:
                print("Extrait :", element["content"][:300])

            if element["type"] == "image":
                print("Figure disponible : OUI")

    print("\nNombre de resultats :", len(results))
    print("Temps total :", round(elapsed, 3), "s")


if __name__ == "__main__":
    main()
