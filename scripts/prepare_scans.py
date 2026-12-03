
from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parents[1]

CORPUS = ROOT / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"
DOCUMENTS = CORPUS / "documents"
OUTPUT = DOCUMENTS / "pdf_scannes"

OUTPUT.mkdir(parents=True, exist_ok=True)

JOBS = [
    {
        "source": DOCUMENTS / "manuels_maintenance"
        / "BEST_PCB_Repair_Manual.pdf",
        "output": OUTPUT / "PCB_maintenance_scan.pdf",
        "pages": [7, 8, 9, 10, 11]
    },
    {
        "source": DOCUMENTS / "manuels_maintenance"
        / "Molex_Quality_Crimping.pdf",
        "output": OUTPUT / "Cablage_inspection_scan.pdf",
        "pages": [5, 6, 7, 8, 9]
    }
]

print("===== PREPARATION DES SCANS =====")

for job in JOBS:

    source = job["source"]
    output = job["output"]

    if not source.exists():
        raise FileNotFoundError(source)

    with pymupdf.open(source) as original:

        with pymupdf.open() as scanned:

            for number in job["pages"]:

                page = original[number - 1]

                pix = page.get_pixmap(
                    dpi=300,
                    colorspace=pymupdf.csRGB,
                    alpha=False
                )

                new_page = scanned.new_page(
                    width=page.rect.width,
                    height=page.rect.height
                )

                new_page.insert_image(
                    new_page.rect,
                    pixmap=pix
                )

            scanned.set_metadata({
                "title": output.stem,
                "subject": "Scan simule pour benchmark OCR",
                "keywords": "OCR, MaintiDoc, 300 DPI"
            })

            if not output.exists():
                scanned.save(
                    output,
                    garbage=4,
                    deflate=True
                )

    with pymupdf.open(output) as result:

        text_pages = sum(
            bool(page.get_text().strip())
            for page in result
        )

        image_pages = sum(
            bool(page.get_image_info())
            for page in result
        )

        success = (
            len(result) == len(job["pages"])
            and text_pages == 0
            and image_pages == len(result)
        )

        print("\nDocument :", output.name)
        print("Source :", source.name)
        print("Pages originales :", job["pages"])
        print("Nombre de pages :", len(result))
        print("Resolution : 300 DPI")
        print("Pages avec texte :", text_pages)
        print("Pages avec images :", image_pages)
        print("TEST :", "PASS" if success else "FAIL")

        if not success:
            raise RuntimeError("Scan invalide")

print("\n===== PREPARATION TERMINEE =====")
print("TEST GLOBAL : PASS")
