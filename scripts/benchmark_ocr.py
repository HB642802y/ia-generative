
import sys
import csv
import time
import re
import statistics
import threading
from pathlib import Path

import pymupdf
import torch
import psutil

from PIL import Image
from jiwer import cer, wer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.ocr import TesseractOCR, EasyOCR

CORPUS = ROOT / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"
DOCS = CORPUS / "documents"
OUTPUT = ROOT / "eval" / "benchmark_ocr.csv"

DPI = 300
REPETITIONS = 3

JOBS = [
    (
        "articles_scientifiques/boite-cart.pdf",
        [3, 5, 11],
        "articles_scientifiques/boite-cart.pdf",
        [3, 5, 11],
        "scan_simule"
    ),
    (
        "pdf_scannes/PCB_maintenance_scan.pdf",
        [1, 2, 3, 4, 5],
        "manuels_maintenance/BEST_PCB_Repair_Manual.pdf",
        [7, 8, 9, 10, 11],
        "scan_simule"
    ),
    (
        "pdf_scannes/Cablage_inspection_scan.pdf",
        [1, 2, 3, 4, 5],
        "manuels_maintenance/Molex_Quality_Crimping.pdf",
        [5, 6, 7, 8, 9],
        "scan_simule"
    ),
    (
        "pdf_scannes/Tektronix_543.pdf",
        [10, 20, 30],
        None,
        [],
        "scan_reel"
    ),
    (
        "pdf_scannes/Tektronix_T4005.pdf",
        [10, 20, 30, 40],
        None,
        [],
        "scan_reel"
    )
]


def normalize(text):
    return re.sub(r"\s+", " ", text.lower()).strip()


def load_samples():
    samples = []

    for source, pages, reference, ref_pages, kind in JOBS:

        with pymupdf.open(DOCS / source) as doc:

            for i, number in enumerate(pages):

                page = doc[number - 1]

                pix = page.get_pixmap(
                    dpi=DPI,
                    colorspace=pymupdf.csRGB,
                    alpha=False
                )

                image = Image.frombytes(
                    "RGB",
                    (pix.width, pix.height),
                    pix.samples
                )

                truth = ""

                if reference:
                    with pymupdf.open(DOCS / reference) as ref:
                        truth = normalize(
                            ref[ref_pages[i] - 1].get_text(sort=True)
                        )

                samples.append({
                    "document": Path(source).name,
                    "page": number,
                    "type_scan": kind,
                    "image": image,
                    "reference": truth
                })

    return samples


def ram_usage():
    process = psutil.Process()
    processes = [process] + process.children(recursive=True)
    total = 0

    for p in processes:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass

    return total / (1024 ** 2)


def measure(engine, image, gpu=False):

    stop = threading.Event()
    peak = [ram_usage()]

    def monitor():
        while not stop.is_set():
            peak[0] = max(peak[0], ram_usage())
            stop.wait(0.02)

    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    worker = threading.Thread(target=monitor, daemon=True)
    worker.start()

    start = time.perf_counter()

    try:
        prediction = engine.extract(image)

        if gpu:
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

    finally:
        stop.set()
        worker.join()

    vram = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if gpu else 0
    )

    return prediction, elapsed, peak[0], vram


def main():

    print("===== BENCHMARK OCR MAINTIDOC =====")

    samples = load_samples()

    print("Pages selectionnees :", len(samples))
    print("Resolution :", DPI)
    print("Repetitions :", REPETITIONS)
    print("CUDA :", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU :", torch.cuda.get_device_name(0))

    results = []

    for name in ["Tesseract", "EasyOCR"]:

        print("\n===== OUTIL :", name, "=====")

        gpu = name == "EasyOCR" and torch.cuda.is_available()

        engine = (
            TesseractOCR()
            if name == "Tesseract"
            else EasyOCR()
        )

        # Echauffement exclu des mesures
        engine.extract(samples[0]["image"])

        for sample in samples:

            times = []
            ram_values = []
            vram_values = []
            cer_values = []
            wer_values = []

            for _ in range(REPETITIONS):

                prediction, elapsed, ram, vram = measure(
                    engine,
                    sample["image"],
                    gpu
                )

                prediction = normalize(prediction)

                times.append(elapsed)
                ram_values.append(ram)
                vram_values.append(vram)

                if sample["reference"]:
                    cer_values.append(
                        cer(sample["reference"], prediction)
                    )
                    wer_values.append(
                        wer(sample["reference"], prediction)
                    )

            row = {
                "outil": name,
                "document": sample["document"],
                "page": sample["page"],
                "type_scan": sample["type_scan"],
                "dpi": DPI,
                "repetitions": REPETITIONS,
                "temps_moyen_s": round(statistics.mean(times), 4),
                "temps_median_s": round(statistics.median(times), 4),
                "CER": round(statistics.mean(cer_values), 6)
                if cer_values else "",
                "WER": round(statistics.mean(wer_values), 6)
                if wer_values else "",
                "RAM_pic_Mo": round(max(ram_values), 2),
                "VRAM_pic_Mo": round(max(vram_values), 2),
                "device": "CUDA" if gpu else "CPU",
                "licence": "Apache-2.0"
            }

            results.append(row)

            print(
                f"{sample['document']} | "
                f"Page {sample['page']} | "
                f"{row['temps_median_s']} s | "
                f"CER={row['CER']} | "
                f"WER={row['WER']} | "
                f"RAM={row['RAM_pic_Mo']} Mo | "
                f"VRAM={row['VRAM_pic_Mo']} Mo"
            )

        del engine

        if gpu:
            torch.cuda.empty_cache()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    print("\n===== RESULTATS GLOBAUX =====")

    for name in ["Tesseract", "EasyOCR"]:

        rows = [r for r in results if r["outil"] == name]
        quality = [r for r in rows if r["CER"] != ""]

        print("\nOutil :", name)
        print("Pages testees :", len(rows))

        print("Temps moyen :", round(
            statistics.mean(r["temps_moyen_s"] for r in rows), 3
        ), "s")

        print("CER moyen :", round(
            100 * statistics.mean(r["CER"] for r in quality), 2
        ), "%")

        print("WER moyen :", round(
            100 * statistics.mean(r["WER"] for r in quality), 2
        ), "%")

        print("RAM maximale :", max(
            r["RAM_pic_Mo"] for r in rows
        ), "Mo")

        print("VRAM maximale :", max(
            r["VRAM_pic_Mo"] for r in rows
        ), "Mo")

    print("\nFichier CSV :", OUTPUT)
    print("Nombre de lignes :", len(results))

    success = len(results) == 40

    print("TEST :", "PASS" if success else "FAIL")

    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
