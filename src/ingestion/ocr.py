
import torch
import pytesseract
import easyocr
import numpy as np

from PIL import Image
from pathlib import Path


TESSERACT_PATH = Path(
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

if TESSERACT_PATH.exists():
    pytesseract.pytesseract.tesseract_cmd = str(
        TESSERACT_PATH
    )


class TesseractOCR:

    def extract(self, image):

        return pytesseract.image_to_string(
            image,
            lang="fra+eng"
        ).strip()


class EasyOCR:

    def __init__(self):

        self.reader = easyocr.Reader(
            ["fr", "en"],
            gpu=torch.cuda.is_available()
        )

    def extract(self, image):

        image = np.array(
            image.convert("RGB")
        )

        results = self.reader.readtext(
            image,
            detail=0,
            paragraph=True
        )

        return "\n".join(results)
