
import csv
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "eval"
OUTPUT = EVAL / "benchmark_outils.csv"

FIELDS = [
    "categorie",
    "outil",
    "modele",
    "device",
    "licence",
    "licence_statut",
    "nombre_pages",
    "pages_reference",
    "nombre_images",
    "nombre_requetes",
    "repetitions",
    "dimension",
    "CER_pct",
    "WER_pct",
    "Hit_at_5_pct",
    "Recall_at_5_pct",
    "Precision_at_5_pct",
    "MRR_at_10",
    "temps_page_moyen_s",
    "temps_page_median_s",
    "temps_indexation_moyen_s",
    "temps_indexation_median_s",
    "temps_requete_moyen_ms",
    "RAM_pic_MiB",
    "VRAM_pic_MiB",
    "fichier_source",
    "limites",
]


def read_csv(filename):
    path = EVAL / filename

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"Fichier vide : {filename}")

    return rows


def number(value):
    return float(value)


def rounded(value):
    return round(value, 4)


def valid_values(rows, column):
    values = []

    for row in rows:
        value = row.get(column, "").strip()

        if value.lower() not in (
            "", "none", "nan", "n/a", "na"
        ):
            values.append(float(value))

    return values


def consolidate_ocr(tool, filename):
    rows = read_csv(filename)

    assert len(rows) == 20, (
        f"{tool} : 20 pages attendues"
    )

    assert all(
        int(r["repetitions"]) == 3 for r in rows
    ), f"{tool} : repetitions invalides"

    cer = valid_values(rows, "CER")
    wer = valid_values(rows, "WER")

    assert len(cer) == 13
    assert len(wer) == 13

    times = valid_values(rows, "temps_moyen_s")
    median_times = valid_values(
        rows, "temps_median_s"
    )

    return {
        "categorie": "OCR",
        "outil": tool,
        "modele": tool,
        "device": rows[0]["device"],
        "licence": rows[0]["licence"],
        "licence_statut": "a_verifier",
        "nombre_pages": len(rows),
        "pages_reference": len(cer),
        "repetitions": 3,
        "CER_pct": rounded(mean(cer) * 100),
        "WER_pct": rounded(mean(wer) * 100),
        "temps_page_moyen_s": rounded(mean(times)),
        "temps_page_median_s": rounded(
            median(median_times)
        ),
        "RAM_pic_MiB": rounded(
            max(valid_values(rows, "RAM_pic_Mo"))
        ),
        "VRAM_pic_MiB": rounded(
            max(valid_values(rows, "VRAM_pic_Mo"))
        ),
        "fichier_source": filename,
        "limites": (
            "Qualite mesuree sur 13 pages avec "
            "reference; 7 pages sans reference. "
            "Mediane des medianes par page."
        ),
    }


def consolidate_visual(tool, model, filename):
    rows = read_csv(filename)

    global_rows = [
        r for r in rows
        if r["groupe"] == "global"
    ]

    assert len(global_rows) == 1

    row = global_rows[0]

    assert int(row["images"]) == 254
    assert int(row["requetes"]) == 30
    assert int(row["repetitions"]) == 3

    limitations = (
        "Corpus desequilibre; classes PCB "
        "provisoires; pertinence photo basee "
        "sur les annotations partagees."
    )

    if tool == "SigLIP2":
        limitations += (
            " Configuration tokenizer a verifier; "
            "variabilite du temps d'indexation."
        )

    return {
        "categorie": "Vision",
        "outil": tool,
        "modele": model,
        "device": row["device"],
        "licence": "",
        "licence_statut": "a_verifier",
        "nombre_images": int(row["images"]),
        "nombre_requetes": int(row["requetes"]),
        "repetitions": int(row["repetitions"]),
        "dimension": int(row["dimension"]),
        "Hit_at_5_pct": rounded(
            number(row["hit_at_5"]) * 100
        ),
        "Recall_at_5_pct": rounded(
            number(row["recall_at_5"]) * 100
        ),
        "Precision_at_5_pct": rounded(
            number(row["precision_at_5"]) * 100
        ),
        "MRR_at_10": rounded(
            number(row["mrr_at_10"])
        ),
        "temps_indexation_moyen_s": rounded(
            number(row["temps_indexation_moyen_s"])
        ),
        "temps_indexation_median_s": rounded(
            number(row["temps_indexation_median_s"])
        ),
        "temps_requete_moyen_ms": rounded(
            number(row["temps_requete_moyen_s"])
            * 1000
        ),
        "RAM_pic_MiB": rounded(
            number(row["ram_pic_mo"])
        ),
        "VRAM_pic_MiB": rounded(
            number(row["vram_pic_mo"])
        ),
        "fichier_source": filename,
        "limites": limitations,
    }


def validate_protocol():
    tesseract = read_csv(
        "benchmark_tesseract_20pages_3rep.csv"
    )
    easyocr = read_csv(
        "benchmark_easyocr_20pages_3rep.csv"
    )

    def page_keys(rows):
        return {
            (
                r["document"],
                r["page"],
                r["dpi"],
                r["type_scan"],
            )
            for r in rows
        }

    assert len(page_keys(tesseract)) == 20
    assert page_keys(tesseract) == page_keys(easyocr)

    clip = read_csv(
        "benchmark_visual_clip_3rep.csv"
    )
    siglip = read_csv(
        "benchmark_visual_siglip2_3rep.csv"
    )

    def query_keys(rows):
        return {
            (
                r["query_id"],
                r["query_type"],
                r["query"],
                r["expected_labels"],
            )
            for r in rows
        }

    assert len(clip) == len(siglip) == 30
    assert len(query_keys(clip)) == 30
    assert query_keys(clip) == query_keys(siglip)

    print("Protocole OCR commun : PASS")
    print("Protocole visuel commun : PASS")


def main():
    print("===== CONSOLIDATION DES BENCHMARKS =====")

    validate_protocol()

    results = [
        consolidate_ocr(
            "Tesseract",
            "benchmark_tesseract_20pages_3rep.csv",
        ),
        consolidate_ocr(
            "EasyOCR",
            "benchmark_easyocr_20pages_3rep.csv",
        ),
        consolidate_visual(
            "CLIP",
            "clip-ViT-B-32 + multilingual text encoder",
            "benchmark_visual_clip_3rep_summary.csv",
        ),
        consolidate_visual(
            "SigLIP2",
            "google/siglip2-base-patch16-224",
            "benchmark_visual_siglip2_3rep_summary.csv",
        ),
    ]

    temporary = OUTPUT.with_suffix(".tmp")

    with temporary.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=FIELDS
        )
        writer.writeheader()
        writer.writerows(results)

    temporary.replace(OUTPUT)

    for row in results:
        print("\n" + "=" * 45)
        print("Outil :", row["outil"])
        print("Categorie :", row["categorie"])
        print("Device :", row["device"])

        if row["categorie"] == "OCR":
            print("CER :", row["CER_pct"], "%")
            print("WER :", row["WER_pct"], "%")
            print(
                "Temps/page :",
                row["temps_page_moyen_s"], "s"
            )
        else:
            print(
                "Hit@5 :", row["Hit_at_5_pct"], "%"
            )
            print(
                "Recall@5 :",
                row["Recall_at_5_pct"], "%"
            )
            print(
                "Precision@5 :",
                row["Precision_at_5_pct"], "%"
            )
            print("MRR@10 :", row["MRR_at_10"])
            print(
                "Indexation :",
                row["temps_indexation_moyen_s"], "s"
            )
            print(
                "Latence :",
                row["temps_requete_moyen_ms"], "ms"
            )

        print("RAM :", row["RAM_pic_MiB"], "MiB")
        print("VRAM :", row["VRAM_pic_MiB"], "MiB")

    saved = read_csv(OUTPUT.name)

    assert len(saved) == 4
    assert len({r["outil"] for r in saved}) == 4

    print("\n===== VALIDATION =====")
    print("Outils consolides :", len(saved))
    print("Fichier genere :", OUTPUT)
    print("Licences : verification restante")
    print("TEST TECHNIQUE : PASS")


if __name__ == "__main__":
    main()
