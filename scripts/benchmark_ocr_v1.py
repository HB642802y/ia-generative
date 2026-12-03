
import sys
import csv
import time
import statistics
from pathlib import Path

import torch
import pymupdf

from PIL import Image
from jiwer import cer, wer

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

OUTPUT = ROOT / "eval" / "benchmark_ocr.csv"

PAGES = [3, 5, 11]
REPETITIONS = 3


def normalize(text):
    return " ".join(text.lower().split())


def main():

    print("===== BENCHMARK OCR =====")

    engines = {
        "Tesseract": TesseractOCR(),
        "EasyOCR": EasyOCR()
    }

    results = []

    with pymupdf.open(PDF) as doc:

        for page_number in PAGES:

            page = doc[page_number - 1]

            reference = normalize(
                page.get_text(sort=True)
            )

            if not reference:
                continue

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

            for name, engine in engines.items():

                print(
                    f"\nTraitement : {name}, "
                    f"page {page_number}",
                    flush=True
                )

                durations = []

                engine.extract(image)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                for i in range(REPETITIONS):

                    start = time.perf_counter()

                    prediction = engine.extract(image)

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()

                    duration = time.perf_counter() - start
                    durations.append(duration)

                    print(
                        f"Repetition {i+1}/{REPETITIONS} : "
                        f"{duration:.3f} s",
                        flush=True
                    )

                prediction = normalize(prediction)

                cer_value = cer(reference, prediction)
                wer_value = wer(reference, prediction)

                duration = statistics.median(durations)

                result = {
                    "outil": name,
                    "document": PDF.name,
                    "page": page_number,
                    "dpi": 300,
                    "repetitions": REPETITIONS,
                    "temps_secondes": round(duration, 4),
                    "CER": round(cer_value, 4),
                    "WER": round(wer_value, 4),
                    "device": (
                        "CUDA"
                        if name == "EasyOCR"
                        and torch.cuda.is_available()
                        else "CPU"
                    ),
                    "licence": "Apache-2.0"
                }

                results.append(result)

                print(f"Temps median : {duration:.3f} s")
                print(f"CER : {cer_value:.2%}")
                print(f"WER : {wer_value:.2%}")

    if not results:
        raise RuntimeError("Aucun resultat OCR")

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n===== RESULTATS MOYENS =====")

    for name in engines:

        rows = [
            r for r in results
            if r["outil"] == name
        ]

        if not rows:
            continue

        print("\nOutil :", name)

        print(
            "Temps moyen :",
            round(statistics.mean(
                r["temps_secondes"] for r in rows
            ), 3),
            "s"
        )

        print(
            "CER moyen :",
            f"{statistics.mean(r['CER'] for r in rows):.2%}"
        )

        print(
            "WER moyen :",
            f"{statistics.mean(r['WER'] for r in rows):.2%}"
        )

    print("\nCSV :", OUTPUT)
    print("TEST : PASS")


if __name__ == "__main__":
    main()
