
import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.recherche.search import SemanticSearch


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--query")
    parser.add_argument("--user", required=True)
    parser.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()

    query = args.query or input("Votre query : ")

    if not query.strip():
        print("Requete vide.")
        return 1

    if not 1 <= args.top_k <= 100:
        print("top-k doit etre compris entre 1 et 100.")
        return 1

    print("\n===== MAINTIDOC RAG CLI =====")
    print("Utilisateur :", args.user)
    print("Query :", query)

    try:

        engine = SemanticSearch()

        results = engine.search(
            query,
            args.user,
            args.top_k
        )

    except PermissionError:

        print("ACCES REFUSE")
        return 1

    if not results:

        print("Aucun resultat autorise.")
        return 0

    for i, result in enumerate(results, 1):

        payload = result.payload

        print(f"\n===== RESULTAT {i} =====")

        print("Document :", payload["filename"])
        print("Page :", payload["page"])
        print("Type :", payload["type"])
        print("Element :", payload["element_id"])
        print("Version :", payload["version"])
        print("Score :", round(result.score, 4))
        print("Extrait :", payload["content"][:500])

    print("\nNombre de resultats :", len(results))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
