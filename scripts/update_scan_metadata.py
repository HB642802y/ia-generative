
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INVENTORY = (
    ROOT
    / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"
    / "inventaire.csv"
)

FILENAME = "PCB_CC_BY_scan_simule.pdf"

with INVENTORY.open(
    "r", encoding="utf-8-sig", newline=""
) as file:

    reader = csv.DictReader(file)
    fields = reader.fieldnames
    rows = list(reader)

matches = [
    row for row in rows
    if row["filename"] == FILENAME
]

if len(matches) != 1:
    raise RuntimeError(
        "Document absent ou ambigu."
    )

row = matches[0]

metadata = {
    "format": "pdf_scanne",
    "version": "scan_simule_v1",
    "equipement_id": "PCB-001",
    "famille": "PCB",
    "access_groups": "maintenance_pcb",
    "description": (
        "Scan simule a 300 DPI des pages 4 a 8 "
        "de boite-cart.pdf. "
        "Source : Ahmed Jawad Rashid et al. "
        "Licence CC BY 4.0. "
        "DOI: 10.1016/j.dib.2025.112296. "
        "Document derive pour validation OCR."
    )
}

if not set(metadata).issubset(fields):
    raise RuntimeError("Colonnes manquantes.")

row.update(metadata)

temporary = INVENTORY.with_suffix(".tmp")

with temporary.open(
    "w", encoding="utf-8-sig", newline=""
) as file:

    writer = csv.DictWriter(
        file, fieldnames=fields
    )

    writer.writeheader()
    writer.writerows(rows)

temporary.replace(INVENTORY)

print("===== METADONNEES OCR =====")

print("Document :", row["filename"])
print("Identifiant :", row["document_id"])

for key, value in metadata.items():
    print(f"{key} : {value}")

print("Documents modifies : 1")
print("TEST TECHNIQUE : PASS")
