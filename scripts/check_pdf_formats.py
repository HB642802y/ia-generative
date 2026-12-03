
from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parents[1]

CORPUS = ROOT / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"

pdf_files = sorted(CORPUS.rglob("*.pdf"))

total_pages = 0
total_errors = 0

print("===== ANALYSE DU CORPUS PDF =====")

for path in pdf_files:
    try:
        with pymupdf.open(path) as doc:
            pages = len(doc)
            text_pages = 0
            image_pages = 0
            scanned_pages = 0
            ocr_possible = 0

            for page in doc:
                text = page.get_text().strip()
                images = page.get_image_info()

                if text:
                    text_pages += 1

                if images:
                    image_pages += 1

                page_area = page.rect.get_area()

                large_image = any(
                    pymupdf.Rect(img["bbox"]).get_area()
                    >= 0.8 * page_area
                    for img in images
                )

                if large_image and not text:
                    scanned_pages += 1

                if large_image and text:
                    ocr_possible += 1

            if scanned_pages == pages:
                pdf_format = "pdf_scanne"
            elif scanned_pages > 0:
                pdf_format = "pdf_mixte"
            elif ocr_possible > pages / 2:
                pdf_format = "pdf_ocrise_probable"
            else:
                pdf_format = "pdf_natif_probable"

            total_pages += pages

            print(f"\nDocument : {path.name}")
            print(f"Pages : {pages}")
            print(f"Pages avec texte : {text_pages}")
            print(f"Pages avec images : {image_pages}")
            print(f"Pages scannees sans texte : {scanned_pages}")
            print(f"Pages potentiellement OCRisees : {ocr_possible}")
            print(f"Format estime : {pdf_format}")

    except Exception as error:
        total_errors += 1
        print(f"\n[ERREUR] {path.name} : {error}")

print("\n===== BILAN =====")
print(f"Nombre de PDF : {len(pdf_files)}")
print(f"Nombre total de pages : {total_pages}")
print(f"Erreurs : {total_errors}")

success = len(pdf_files) == 12 and total_errors == 0

print("TEST :", "PASS" if success else "FAIL")
