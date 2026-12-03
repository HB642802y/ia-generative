
import sys
import tempfile
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.pdf_extractor import extract_pdf


PDF = (
    ROOT
    / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"
    / "documents"
    / "articles_scientifiques"
    / "boite-cart.pdf"
)


def main():

    print("===== TEST INTEGRATION OCR =====")

    if not PDF.is_file():
        raise FileNotFoundError(PDF)

    with tempfile.TemporaryDirectory() as folder:

        scanned_pdf = Path(folder) / "test_scan.pdf"

        # 1. Simulation d'un PDF scanne
        with pymupdf.open(PDF) as source:

            page = source[4]

            pix = page.get_pixmap(
                dpi=300,
                alpha=False
            )

            with pymupdf.open() as target:

                new_page = target.new_page(
                    width=page.rect.width,
                    height=page.rect.height
                )

                new_page.insert_image(
                    new_page.rect,
                    pixmap=pix
                )

                target.save(scanned_pdf)

        print("Creation du PDF scanne : PASS")

        # 2. Verification de l'absence de texte natif
        with pymupdf.open(scanned_pdf) as doc:

            assert not doc[0].get_text().strip(), (
                "Le PDF contient du texte natif"
            )

        print("PDF sans texte natif : PASS")

        # 3. Extraction avec Tesseract
        elements = extract_pdf(
            scanned_pdf,
            scanned=True
        )

        # 4. Recuperation du texte
        texts = [
            e for e in elements
            if e["type"] == "texte"
        ]

        images = [
            e for e in elements
            if e["type"] == "image"
        ]

        text = " ".join(
            e["content"] for e in texts
        )

        print("\n===== RESULTATS OCR =====")

        print("Elements texte :", len(texts))
        print("Elements image :", len(images))
        print("Caracteres OCR :", len(text))
        print("Nombre de mots :", len(text.split()))

        print("\nExtrait OCR :")
        print(text[:500])

        # 5. Verification des resultats
        success = (
            len(text.strip()) > 0
            and "circuit" in text.lower()
            and len(images) > 0
            and all(
                e.get("extraction_method") == "ocr"
                for e in texts
            )
        )

        print("\nTEST :", "PASS" if success else "FAIL")

        return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
