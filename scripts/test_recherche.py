
import argparse
import re
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"


def rechercher(query):

    results = []
    words = set(re.findall(r"\w+", query.lower()))

    for pdf in CORPUS.rglob("*.pdf"):

        with pymupdf.open(pdf) as doc:

            for index, page in enumerate(doc):

                text = page.get_text()

                page_words = set(
                    re.findall(r"\w+", text.lower())
                )

                score = len(words & page_words)

                if score > 0:
                    results.append({
                        "document": pdf.name,
                        "page": index + 1,
                        "score": score,
                        "text": text[:400]
                    })

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return results[:5]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--query")
    parser.add_argument("--user", required=True)
    parser.add_argument("--expected-doc")
    parser.add_argument("--expected-page", type=int)

    args = parser.parse_args()

    query = args.query or input("Votre query : ")

    print("\n===== MAINTIDOC CLI =====")
    print("Utilisateur :", args.user)
    print("Query :", query)
    print("Mode : recherche lexicale de test")
    print("ATTENTION : controle d'acces non implemente")

    results = rechercher(query)

    if not results:
        print("Aucun resultat trouve.")

    for i, result in enumerate(results, 1):

        print(f"\n--- RESULTAT {i} ---")
        print("Document :", result["document"])
        print("Page :", result["page"])
        print("Score :", result["score"])
        print("Extrait :", result["text"])

    if args.expected_doc:

        success = any(
            r["document"] == args.expected_doc
            and (
                args.expected_page is None
                or r["page"] == args.expected_page
            )
            for r in results
        )

        print("\nTEST :", "PASS" if success else "FAIL")

        return 0 if success else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
