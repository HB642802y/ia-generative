
import sys
import time
from pathlib import Path

import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.ocr import TesseractOCR, EasyOCR


PDF = (
    ROOT
    / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"
    / "documents"
    / "articles_scientifiques"
    / "boite-cart.pdf"
)


def main():

    print("===== BENCHMARK OCR =====")

    with pymupdf.open(PDF) as doc:

        page = doc[4]

        pix = page.get_pixmap(
            dpi=300,
            colorspace=pymupdf.csRGB,
            alpha=False
        )

        image = Image.frombytes(
            "RGB",
            (pix.width, pix.height),
            pix.samples
        )

    engines = {
        "Tesseract": TesseractOCR(),
        "EasyOCR": EasyOCR()
    }

    success = True

    for name, engine in engines.items():

        start = time.perf_counter()

        text = engine.extract(image)

        duration = time.perf_counter() - start

        print(f"\n===== {name} =====")

        print("Temps :", round(duration, 3), "s")
        print("Caracteres :", len(text))
        print("Mots :", len(text.split()))
        print("Extrait :", text[:500])

        passed = bool(text.strip())

        print("TEST :", "PASS" if passed else "FAIL")

        success = success and passed

    print("\nTEST GLOBAL :", "PASS" if success else "FAIL")

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
