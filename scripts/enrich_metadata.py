
import csv
import shutil
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

CORPUS = ROOT / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"

INVENTORY = CORPUS / "inventaire.csv"

PCB = "maintenance_pcb"
CABLE = "maintenance_cablage"
COMMON = f"{PCB};{CABLE}"

# Classification pedagogique.
# Les versions inconnues ne sont pas inventees.

PDF_METADATA = {
    "boite-cart.pdf": (
        "pdf_natif", "1.0",
        "PCB-001", "PCB", PCB,
        "Article scientifique sur les defauts PCB"
    ),

    "electronics-15-05047-v2.pdf": (
        "pdf_natif", "non_verifiee",
        "CAB-001", "CABLAGE", CABLE,
        "Inspection des defauts de faisceaux electriques"
    ),

    "PCBA_Measurement.pdf": (
        "pdf_natif", "non_verifiee",
        "PCB-002", "PCB", PCB,
        "Mesures et inspection PCBA"
    ),

    "BEST_PCB_Repair_Manual.pdf": (
        "pdf_natif", "non_verifiee",
        "PCB-003", "PCB", PCB,
        "Manuel de reparation des cartes electroniques"
    ),

    "Molex_Quality_Crimping.pdf": (
        "pdf_natif", "Rev D",
        "CAB-002", "CABLAGE", CABLE,
        "Manuel de qualite du sertissage"
    ),

    "NASA-STD-8739.12A.pdf": (
        "pdf_natif", "A",
        "MET-001", "METROLOGIE", COMMON,
        "Documentation technique de metrologie"
    ),

    "NASA-STD-8739.3.pdf": (
        "pdf_natif", "non_verifiee",
        "PCB-004", "PCB", PCB,
        "Exigences techniques de soudure"
    ),

    "Cablage_inspection_scan.pdf": (
        "pdf_scanne", "scan_simule_v1",
        "CAB-002", "CABLAGE", CABLE,
        "Scan simule pour evaluation OCR"
    ),

    "PCB_maintenance_scan.pdf": (
        "pdf_scanne", "scan_simule_v1",
        "PCB-003", "PCB", PCB,
        "Scan simule pour evaluation OCR"
    ),

    "Tektronix_543.pdf": (
        "pdf_mixte", "non_verifiee",
        "INST-001", "INSTRUMENTATION", "",
        "Manuel mixte en attente de validation"
    ),

    "Tektronix_T4005.pdf": (
        "pdf_mixte", "non_verifiee",
        "INST-002", "INSTRUMENTATION", "",
        "Manuel mixte en attente de validation"
    ),

    "NASA_8739.4A_change2.pdf": (
        "pdf_natif", "A-change2",
        "CAB-003", "CABLAGE", CABLE,
        "Norme cablage - version historique"
    ),

    "NASA_8739.4A_change3.pdf": (
        "pdf_natif", "A-change3",
        "CAB-003", "CABLAGE", CABLE,
        "Norme cablage - version historique"
    ),

    "NASA_8739.4A_change4.pdf": (
        "pdf_natif", "A-change4",
        "CAB-003", "CABLAGE", CABLE,
        "Norme cablage - version la plus recente du corpus"
    ),
}


def main():
    print("===== ENRICHISSEMENT DES METADONNEES =====")

    with INVENTORY.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    required = {
        "filename",
        "relative_path",
        "document_type",
        "format",
        "version",
        "equipement_id",
        "famille",
        "access_groups",
        "description",
        "duplicate_of",
    }

    if not fields or not required.issubset(fields):
        raise ValueError("Colonnes inventaire manquantes")

    pdf_rows = [
        r for r in rows
        if r["document_type"] == "pdf"
    ]

    pdf_names = [r["filename"] for r in pdf_rows]

    if len(pdf_names) != len(set(pdf_names)):
        raise ValueError("Noms PDF ambigus")

    if set(pdf_names) != set(PDF_METADATA):
        raise ValueError(
            "La liste des PDF ne correspond pas "
            "a la classification attendue"
        )

    backup_dir = ROOT / "backups"
    backup_dir.mkdir(exist_ok=True)

    backup = backup_dir / "inventaire_avant_enrichissement.csv"

    if not backup.exists():
        shutil.copy2(INVENTORY, backup)

    modified = 0

    for row in rows:
        filename = row["filename"]

        path = row["relative_path"].replace(
            "\\", "/"
        ).lower()

        doc_type = row["document_type"]

        if doc_type == "pdf":
            (
                row["format"],
                row["version"],
                row["equipement_id"],
                row["famille"],
                row["access_groups"],
                row["description"],
            ) = PDF_METADATA[filename]

            modified += 1

        elif path.startswith("images/images/"):
            if doc_type == "image":
                row.update({
                    "format": "image_pcb",
                    "version": "corpus_v1",
                    "equipement_id": "PCB-001",
                    "famille": "PCB",
                    "access_groups": PCB,
                    "description": "Image de defaut PCB",
                })

                modified += 1

        elif path.startswith("documents/labels/"):
            row.update({
                "format": "annotation_yolo",
                "version": "corpus_v1",
                "equipement_id": "PCB-001",
                "famille": "PCB",
                "access_groups": PCB,
                "description": "Annotation YOLO PCB",
            })

            modified += 1

        elif (
            "plug_calbe_tie_detection/" in path
            and doc_type in ("image", "annotation")
        ):
            row.update({
                "format": (
                    "image_cablage"
                    if doc_type == "image"
                    else "annotation_labelme"
                ),
                "version": "corpus_v1",
                "equipement_id": "CAB-001",
                "famille": "CABLAGE",
                "access_groups": CABLE,
                "description": (
                    "Inspection visuelle du cablage"
                ),
            })

            modified += 1

    allowed_groups = {PCB, CABLE}

    for row in rows:
        groups = {
            g.strip()
            for g in row["access_groups"].split(";")
            if g.strip()
        }

        if not groups.issubset(allowed_groups):
            raise ValueError(
                f"Groupe invalide : {row['filename']}"
            )

    temp = INVENTORY.with_suffix(".tmp")

    with temp.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

    temp.replace(INVENTORY)

    print("\n===== DISTRIBUTION PAR FAMILLE =====")

    families = Counter(
        r["famille"] or "NON_CLASSE"
        for r in rows
    )

    for family, count in families.items():
        print(family, ":", count)

    print("\n===== DISTRIBUTION PAR FORMAT =====")

    formats = Counter(
        r["format"] or "NON_CLASSE"
        for r in rows
    )

    for fmt, count in formats.items():
        print(fmt, ":", count)

    print("\n===== PERMISSIONS =====")

    permissions = Counter(
        r["access_groups"] or "NON_AUTORISE"
        for r in rows
    )

    for group, count in permissions.items():
        print(group, ":", count)

    authorized_pdfs = [
        r for r in pdf_rows
        if r["access_groups"]
        and r["format"] in (
            "pdf_natif", "pdf_scanne"
        )
    ]

    print("\n===== VALIDATION =====")

    print("Fichiers inventories :", len(rows))
    print("Fichiers traites :", modified)
    print("PDF inventories :", len(pdf_rows))
    print("PDF eligibles techniquement :", len(authorized_pdfs))
    print("Sauvegarde :", backup)
    print("Inventaire :", INVENTORY)

    print("TEST TECHNIQUE : PASS")


if __name__ == "__main__":
    main()
