
import sys
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.indexation.embeddings_image import ImageEmbedder


CORPUS = ROOT / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"

IMAGE_DIR = CORPUS / "images" / "images"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--query", type=str)
    parser.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()

    query = args.query

    if not query:
        query = input("Votre question : ").strip()

    if not query.strip():
        raise ValueError("Question vide")

    if args.top_k <= 0:
        raise ValueError("top-k doit etre positif")

    print("\n===== TEST EMBEDDINGS VISUELS =====")

    extensions = {".jpg", ".jpeg", ".png"}

    paths = sorted([
        path for path in IMAGE_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in extensions
    ])

    if not paths:
        raise RuntimeError(
            "Aucune image trouvee dans " + str(IMAGE_DIR)
        )

    print("Images trouvees :", len(paths))

    embedder = ImageEmbedder(multilingual=True)

    images = []

    for path in paths:

        with Image.open(path) as image:
            images.append(image.convert("RGB"))

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start = time.perf_counter()

    image_vectors = embedder.encode_images(images)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    image_time = time.perf_counter() - start

    print("\nDimensions images :", image_vectors.shape)
    print("Temps vectorisation :", round(image_time, 3), "s")

    start = time.perf_counter()

    query_vector = embedder.encode_text(query)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    query_time = time.perf_counter() - start

    print("Dimension requete :", query_vector.shape)
    print("Temps requete :", round(query_time, 3), "s")

    # Similarite cosinus : vecteurs normalises
    scores = image_vectors @ query_vector

    ranking = np.argsort(-scores)[:args.top_k]

    print("\n===== RESULTATS =====")
    print("Question :", query)

    for rank, index in enumerate(ranking, start=1):

        print(f"\nResultat {rank}")
        print("Image :", paths[index].name)
        print("Score :", round(float(scores[index]), 4))
        print("Chemin :", paths[index].relative_to(CORPUS))

    success = (
        image_vectors.shape == (len(paths), 512)
        and query_vector.shape == (512,)
        and np.isfinite(image_vectors).all()
        and np.isfinite(query_vector).all()
        and np.isfinite(scores).all()
        and len(ranking) > 0
    )

    print("\nTEST :", "PASS" if success else "FAIL")

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
