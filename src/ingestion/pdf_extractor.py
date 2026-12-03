
from pathlib import Path

import pymupdf
from PIL import Image

def extract_pdf(pdf_path, scanned=False):

    pdf_path = Path(pdf_path)
    elements = []

    ocr = None

    if scanned:
        from src.ingestion.ocr import TesseractOCR
        ocr = TesseractOCR()

    with pymupdf.open(pdf_path) as doc:

        for page_index, page in enumerate(doc):

            page_number = page_index + 1

            # Extraction du texte
            if scanned:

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

                text = ocr.extract(image)

            else:

                text = page.get_text().strip()

            if text:

                elements.append({
                    "document": pdf_path.name,
                    "page": page_number,
                    "element_id": f"p{page_number}_text",
                    "type": "texte",
                    "content": text,
                    "extraction_method": (
                        "ocr" if scanned else "native"
                    )
                })

            # Extraction des tableaux natifs
            if not scanned:

                tables = page.find_tables()

                for i, table in enumerate(tables.tables):

                    elements.append({
                        "document": pdf_path.name,
                        "page": page_number,
                        "element_id": (
                            f"p{page_number}_table_{i}"
                        ),
                        "type": "tableau",
                        "content": table.to_markdown()
                    })

            # Extraction des images
            for i, image in enumerate(
                page.get_images(full=True)
            ):

                xref = image[0]
                data = doc.extract_image(xref)

                if not data:
                    continue

                elements.append({
                    "document": pdf_path.name,
                    "page": page_number,
                    "element_id": (
                        f"p{page_number}_image_{i}"
                    ),
                    "type": "image",
                    "extension": data["ext"],
                    "content": data["image"]
                })

    return elements