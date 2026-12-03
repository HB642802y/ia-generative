
import csv
import hashlib
from pathlib import Path
from collections import Counter

import yaml

ROOT = Path(__file__).resolve().parents[1]

CORPUS = ROOT / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"

INVENTORY = CORPUS / "inventaire.csv"

VISUAL_CSV = ROOT / "eval" / "visual_corpus.csv"

USERS_CONFIG = ROOT / "config" / "utilisateurs.yaml"

ALLOWED_GROUPS = {
    "maintenance_pcb",
    "maintenance_cablage",
}


def read_csv(path):
    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def get_groups(row):
    return {
        group.strip()
        for group in row["access_groups"].split(";")
        if group.strip()
    }


def main():
    print("===== VALIDATION DU CORPUS =====")

    rows = read_csv(INVENTORY)
    visual_rows = read_csv(VISUAL_CSV)

    errors = []
    warnings = []

    ids = Counter(
        row["document_id"] for row in rows
    )

    by_id = {
        row["document_id"]: row
        for row in rows
    }

    by_path = {}

    for doc_id, count in ids.items():
        if not doc_id or count != 1:
            errors.append(
                f"Identifiant invalide : {doc_id}"
            )

    print("\nVerification des fichiers...")

    for i, row in enumerate(rows, start=1):
        path = (
            CORPUS / row["relative_path"]
        ).resolve()

        if not path.is_relative_to(CORPUS.resolve()):
            errors.append(
                f"Chemin interdit : {path}"
            )
            continue

        if not path.is_file():
            errors.append(
                f"Fichier absent : {path}"
            )
            continue

        if path in by_path:
            errors.append(
                f"Chemin duplique : {path}"
            )

        by_path[path] = row

        if sha256_file(path) != row["sha256"]:
            errors.append(
                f"SHA256 invalide : {row['filename']}"
            )

        if path.stat().st_size != int(
            row["size_bytes"]
        ):
            errors.append(
                f"Taille invalide : {row['filename']}"
            )

        groups = get_groups(row)

        if not groups.issubset(ALLOWED_GROUPS):
            errors.append(
                f"Permission invalide : {row['filename']}"
            )

        if groups:
            for field in [
                "format",
                "version",
                "famille",
                "equipement_id",
            ]:
                if not row[field].strip():
                    errors.append(
                        f"{field} absent : "
                        f"{row['filename']}"
                    )

        if i % 100 == 0 or i == len(rows):
            print(f"Fichiers : {i}/{len(rows)}")

    print("\nVerification des doublons...")

    duplicates = [
        row for row in rows
        if row["duplicate_of"].strip()
    ]

    for row in duplicates:
        original = by_id.get(
            row["duplicate_of"]
        )

        if original is None:
            errors.append(
                f"Original introuvable : "
                f"{row['filename']}"
            )
            continue

        if original["sha256"] != row["sha256"]:
            errors.append(
                f"Doublon incoherent : "
                f"{row['filename']}"
            )

        if get_groups(original) != get_groups(row):
            errors.append(
                f"Permissions differentes entre "
                f"doublons : {row['filename']}"
            )

    print("\nVerification du corpus visuel...")

    visual_hashes = set()
    visual_counts = Counter()

    for visual in visual_rows:
        path = (
            ROOT / visual["image_path"]
        ).resolve()

        inventory_row = by_path.get(path)

        if inventory_row is None:
            errors.append(
                f"Image hors inventaire : {path}"
            )
            continue

        if inventory_row["document_type"] != "image":
            errors.append(
                f"Type image invalide : {path}"
            )

        if not get_groups(inventory_row):
            errors.append(
                f"Image sans permission : {path}"
            )

        if visual["sha256"] != inventory_row["sha256"]:
            errors.append(
                f"Hash visuel incoherent : {path}"
            )

        if visual["sha256"] in visual_hashes:
            errors.append(
                f"Image visuelle dupliquee : {path}"
            )

        visual_hashes.add(visual["sha256"])

        if not visual["labels"].strip():
            errors.append(
                f"Image sans annotation : {path}"
            )

        visual_counts[visual["source"]] += 1

    print("\nVerification de la configuration YAML...")

    with USERS_CONFIG.open(
        "r", encoding="utf-8"
    ) as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict) or not config:
        errors.append(
            "Configuration utilisateurs invalide"
        )

    pdf_rows = [
        row for row in rows
        if row["document_type"] == "pdf"
    ]

    eligible_pdfs = [
        row for row in pdf_rows
        if get_groups(row)
        and row["format"] in {
            "pdf_natif",
            "pdf_scanne",
        }
        and not row["duplicate_of"].strip()
    ]

    excluded_pdfs = [
        row for row in pdf_rows
        if row not in eligible_pdfs
    ]

    print("\n===== SYNTHESE =====")

    print("Fichiers :", len(rows))

    print(
        "Fichiers uniques :",
        len({r["sha256"] for r in rows})
    )

    print("Doublons :", len(duplicates))
    print("PDF :", len(pdf_rows))

    print(
        "PDF eligibles techniquement :",
        len(eligible_pdfs)
    )

    print("Images annotees :", len(visual_rows))

    for source, count in visual_counts.items():
        print(source, ":", count)

    print("\n===== PDF EXCLUS =====")

    for row in excluded_pdfs:
        print(
            row["filename"],
            "|",
            row["format"]
        )

    warnings.append(
        "Les annotations PCB restent provisoires."
    )

    warnings.append(
        "Les licences documentaires restent a verifier."
    )

    warnings.append(
        "Les permissions YAML doivent etre testees "
        "avec les utilisateurs reels du demonstrateur."
    )

    print("\n===== AVERTISSEMENTS =====")

    for warning in warnings:
        print("-", warning)

    print("\n===== ERREURS =====")

    for error in errors:
        print("-", error)

    print("Nombre d'erreurs :", len(errors))

    if errors:
        print("TEST TECHNIQUE : FAIL")
        raise SystemExit(1)

    print("TEST TECHNIQUE : PASS")


if __name__ == "__main__":
    main()
