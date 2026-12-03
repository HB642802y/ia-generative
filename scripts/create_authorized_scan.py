
from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parents[1]

CORPUS = ROOT / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"

source = next(CORPUS.rglob("boite-cart.pdf"))

output = (
    CORPUS
    / "documents"
    / "pdf_scannes"
    / "PCB_CC_BY_scan_simule.pdf"
)

output.parent.mkdir(parents=True, exist_ok=True)

if output.exists():
    raise FileExistsError(output)

print("===== CREATION PDF SCANNE =====")

with pymupdf.open(source) as original:
    with pymupdf.open() as scanned:

        for index in range(3, 8):

            page = original[index]

            pix = page.get_pixmap(
                dpi=300,
                alpha=False
            )

            new_page = scanned.new_page(
                width=page.rect.width,
                height=page.rect.height
            )

            new_page.insert_image(
                new_page.rect,
                stream=pix.tobytes("png")
            )

            print(f"Page source {index + 1} : PASS")

        scanned.set_metadata({
            "title": "PCB - Scan simule",
            "author": "Ahmed Jawad Rashid et al.",
            "subject": (
                "Pages 4-8 de PCB-defect. "
                "CC BY 4.0. "
                "DOI: 10.1016/j.dib.2025.112296. "
                "Transformation en images 300 DPI."
            )
        })

        scanned.save(
            output,
            garbage=4,
            deflate=True
        )

with pymupdf.open(output) as pdf:

    assert len(pdf) == 5

    for page in pdf:
        assert not page.get_text().strip()

print("\nFichier :", output.name)
print("Pages : 5")
print("Resolution : 300 DPI")
print("Couche texte : absente")
print("Licence source : CC BY 4.0")
print("TEST TECHNIQUE : PASS")
