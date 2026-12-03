
import sys
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.indexation.minio_store import MinioStore

CORPUS = ROOT / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"


def main():

    print("===== TEST MINIO =====")

    store = MinioStore()
    store.initialize()

    pdf = (
        CORPUS
        / "documents"
        / "articles_scientifiques"
        / "boite-cart.pdf"
    )

    if not pdf.is_file():

        print("PDF introuvable")
        return 1

    object_key = "tests/boite-cart.pdf"

    store.upload_file(
        pdf,
        object_key,
        content_type="application/pdf"
    )

    print("Document envoye :", pdf.name)

    downloaded = store.download_bytes(object_key)

    original_hash = hashlib.sha256(
        pdf.read_bytes()
    ).hexdigest()

    downloaded_hash = hashlib.sha256(
        downloaded
    ).hexdigest()

    print("Taille originale :", pdf.stat().st_size)
    print("Taille telechargee :", len(downloaded))

    success = original_hash == downloaded_hash

    print(
        "Integrite SHA256 :",
        "PASS" if success else "FAIL"
    )

    print("TEST :", "PASS" if success else "FAIL")

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
