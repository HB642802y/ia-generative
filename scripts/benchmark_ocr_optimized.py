
import sys
import csv
import time
import re
import gc
import argparse
import statistics
import threading
from pathlib import Path

import pymupdf
import psutil

from PIL import Image
from jiwer import cer, wer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DOCS = (
    ROOT
    / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"
    / "documents"
)

DPI = 300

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


def ram_usage():
    process = psutil.Process()
    total = 0

    for p in [process] + process.children(recursive=True):
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass

    return total / 1024**2


def load_image(source, number):

    with pymupdf.open(DOCS / source) as doc:

        pix = doc[number - 1].get_pixmap(
            dpi=DPI,
            colorspace=pymupdf.csRGB,
            alpha=False
        )

        image = Image.frombytes(
            "RGB",
            (pix.width, pix.height),
            pix.samples
        )

        del pix

    return image


def load_reference(source, number):

    if source is None:
        return ""

    with pymupdf.open(DOCS / source) as doc:
        return normalize(
            doc[number - 1].get_text(sort=True)
        )


def measure(engine, image, torch_module=None):

    gpu = torch_module is not None

    stop = threading.Event()
    peak = [ram_usage()]

    def monitor():
        while not stop.is_set():
            peak[0] = max(peak[0], ram_usage())
            stop.wait(0.02)

    if gpu:
        torch_module.cuda.synchronize()
        torch_module.cuda.reset_peak_memory_stats()

    worker = threading.Thread(
        target=monitor,
        daemon=True
    )

    worker.start()

    start = time.perf_counter()

    try:
        prediction = engine.extract(image)

        if gpu:
            torch_module.cuda.synchronize()

        elapsed = time.perf_counter() - start

    finally:
        stop.set()
        worker.join()

    vram = (
        torch_module.cuda.max_memory_allocated() / 1024**2
        if gpu else 0
    )

    return prediction, elapsed, peak[0], vram


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--outil",
        choices=["tesseract", "easyocr"],
        required=True
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=3
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=20
    )

    args = parser.parse_args()

    if args.repetitions < 1 or not 1 <= args.limit <= 20:
        parser.error("Parametres invalides")

    torch_module = None

    if args.outil == "tesseract":

        import pytesseract

        executable = Path(
            r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        )

        if executable.exists():
            pytesseract.pytesseract.tesseract_cmd = str(
                executable
            )

        class Engine:
            def extract(self, image):
                return pytesseract.image_to_string(
                    image,
                    lang="fra+eng"
                ).strip()

        engine = Engine()
        device = "CPU"

    else:

        import torch
        from src.ingestion.ocr import EasyOCR

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA indisponible")

        torch_module = torch
        engine = EasyOCR()

        detector = next(
            engine.reader.detector.parameters()
        ).device

        recognizer = next(
            engine.reader.recognizer.parameters()
        ).device

        if detector.type != "cuda" or recognizer.type != "cuda":
            raise RuntimeError("EasyOCR non charge sur GPU")

        device = "CUDA"

        print("GPU :", torch.cuda.get_device_name(0))
        print("Detecteur :", detector)
        print("Reconnaissance :", recognizer)

    samples = []

    for source, pages, reference, ref_pages, kind in JOBS:

        for i, page in enumerate(pages):

            samples.append({
                "source": source,
                "page": page,
                "reference": reference,
                "reference_page": ref_pages[i]
                if reference else None,
                "type_scan": kind
            })

    samples = samples[:args.limit]

    output = ROOT / "eval" / (
        f"benchmark_{args.outil}"
        f"_{args.limit}pages"
        f"_{args.repetitions}rep.csv"
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "outil", "document", "page",
        "type_scan", "dpi", "repetitions",
        "temps_moyen_s", "temps_median_s",
        "CER", "WER", "RAM_pic_Mo",
        "VRAM_pic_Mo", "device", "licence"
    ]

    print("\n===== BENCHMARK OCR OPTIMISE =====")
    print("Outil :", args.outil)
    print("Device :", device)
    print("Pages :", len(samples))
    print("Repetitions :", args.repetitions)

    # Echauffement non mesure
    first = samples[0]

    with load_image(first["source"], first["page"]) as image:
        engine.extract(image)

    gc.collect()

    results = []
    global_start = time.perf_counter()

    with output.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        f.flush()

        for index, sample in enumerate(samples, 1):

            truth = load_reference(
                sample["reference"],
                sample["reference_page"]
            )

            times = []
            ram_values = []
            vram_values = []
            cer_values = []
            wer_values = []

            print(
                f"\n[{index}/{len(samples)}] "
                f"{Path(sample['source']).name} "
                f"- Page {sample['page']}",
                flush=True
            )

            with load_image(
                sample["source"],
                sample["page"]
            ) as image:

                for rep in range(args.repetitions):

                    prediction, elapsed, ram, vram = measure(
                        engine,
                        image,
                        torch_module
                    )

                    prediction = normalize(prediction)

                    times.append(elapsed)
                    ram_values.append(ram)
                    vram_values.append(vram)

                    if truth:
                        cer_values.append(cer(truth, prediction))
                        wer_values.append(wer(truth, prediction))

                    print(
                        f"  Rep {rep+1}/{args.repetitions}"
                        f" | {elapsed:.2f} s"
                        f" | RAM {ram:.0f} Mo"
                        f" | VRAM {vram:.0f} Mo",
                        flush=True
                    )

            row = {
                "outil": args.outil,
                "document": Path(sample["source"]).name,
                "page": sample["page"],
                "type_scan": sample["type_scan"],
                "dpi": DPI,
                "repetitions": args.repetitions,
                "temps_moyen_s": statistics.mean(times),
                "temps_median_s": statistics.median(times),
                "CER": statistics.mean(cer_values)
                if cer_values else "",
                "WER": statistics.mean(wer_values)
                if wer_values else "",
                "RAM_pic_Mo": max(ram_values),
                "VRAM_pic_Mo": max(vram_values),
                "device": device,
                "licence": "Apache-2.0"
            }

            writer.writerow(row)
            f.flush()

            results.append(row)

            gc.collect()

            elapsed_total = time.perf_counter() - global_start

            remaining = (
                elapsed_total / index
                * (len(samples) - index)
            )

            print(
                f"Progression : {100*index/len(samples):.0f}%"
                f" | Reste estime : {remaining/60:.1f} min",
                flush=True
            )

    quality = [r for r in results if r["CER"] != ""]

    print("\n===== RESULTATS GLOBAUX =====")
    print("Outil :", args.outil)
    print("Pages :", len(results))
    print("Pages avec reference :", len(quality))

    print("Temps moyen :", round(
        statistics.mean(r["temps_moyen_s"] for r in results), 3
    ), "s")

    if quality:
        print("CER moyen :", round(
            100 * statistics.mean(r["CER"] for r in quality), 2
        ), "%")

        print("WER moyen :", round(
            100 * statistics.mean(r["WER"] for r in quality), 2
        ), "%")

    print("RAM maximale :", round(max(
        r["RAM_pic_Mo"] for r in results
    ), 2), "Mo")

    print("VRAM maximale :", round(max(
        r["VRAM_pic_Mo"] for r in results
    ), 2), "Mo")

    print("Duree totale :", round(
        (time.perf_counter() - global_start) / 60, 2
    ), "min")

    print("CSV :", output)
    print("TEST : PASS")


if __name__ == "__main__":
    main()
