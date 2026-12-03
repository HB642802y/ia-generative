
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.indexation.embeddings_text import TextEmbedder


def main():

    embedder = TextEmbedder()

    print("===== MAINTIDOC - BGE-M3 =====")
    print("Modele :", embedder.model_name)
    print("Device :", embedder.device)
    print("Dimension :", embedder.dimension)

    documents = [
        "PCB defects include mouse bite and short circuit.",
        "The weather is sunny today.",
        "Printed circuit boards have manufacturing defects."
    ]

    query = input("\nVotre query : ")

    query_vector = embedder.encode_query(query)
    doc_vectors = embedder.encode(documents)

    scores = doc_vectors @ query_vector

    for i in scores.argsort()[::-1]:

        print("\nDocument :", documents[i])
        print("Score :", round(float(scores[i]), 4))

    success = (
        embedder.dimension == 1024
        and scores[0] > scores[1]
        and scores[2] > scores[1]
    )

    print("\nTEST :", "PASS" if success else "FAIL")

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
